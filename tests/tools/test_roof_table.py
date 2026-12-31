"""tools/roof_table.py: synthetic op_profile JSONs -> ROOF table, ranking and predicted-vs-served line."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("roof_table", ROOT / "tools" / "roof_table.py")
rt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rt)

BW = 1000.0   # GB/s -> 1 GB read = 1 ms


def op(cls, node, ms, nbytes=0, flops=0):
    return {"class": cls, "node": node, "ms": ms, "count": 1, "bytes": nbytes, "flops": flops}


def write(tmp, name, **kw):
    p = {"schema": 1, "machine": "mac", "backend": "metal", "model": "nano", "date": "2026-12-18", "goal": "decode_t1", "ctx": 2048,
         "rows_per_pass": 1, "wall_ms": 10.0, "bandwidth_gbs": BW, "flops_peak_tflops": 100.0, "ops": []}
    p.update(kw)
    (tmp / name).write_text(json.dumps(p))


def test_cells_rank_and_gap(tmp_path):
    ops = [op("dense_linear", "bf16:mlp", 4.0, 2_000_000_000),      # floor 2 ms -> 50 %
           op("attention", "gdn", 2.0, 1_000_000_000),               # scan, floor 1 ms -> 50 %
           op("moe_experts", "mx", 3.0, 3_000_000_000),              # 100 %
           op("glue", "executor between nodes", 50.0),               # eager python time: dropped
           op("glue", "add", 1.0)]                                   # no ceiling -> 0 %
    write(tmp_path, "mac_nano_decode_t1_ctx2048.json", ops=ops)
    write(tmp_path, "mac_ds41-smallpf_prefill.json", model="ds41-smallpf", ops=ops)   # not a flagship: ignored
    profs = rt.load_profiles([str(tmp_path)])
    assert len(profs) == 1
    a = rt.aggregate(next(iter(profs.values())))
    assert a["dense"] == [4.0, 2.0] and a["scan"] == [2.0, 1.0] and a["moe"] == [3.0, 3.0] and a["glue"] == [1.0, 0.0]
    assert a["attn"] == [0.0, 0.0] and a["host"] == [0.0, 0.0]
    sb = tmp_path / "SB.md"
    sb.write_text("| mac | nano | dec1u | 50.0 | sha |\n")
    text = rt.render(profs, rt.served_cells(str(sb)), "cmd")
    assert "| dense GEMM/GEMV | 50% (w40)" in text and "| scan / recurrence | 50% (w20)" in text
    assert "UNMEASURED" in text                                        # other machines / flagships
    work = text.split("## Work list")[1].split("## Predicted")[0].splitlines()
    assert "dense GEMM/GEMV at 50%" in work[1]                          # 0.4 x 0.5 = 20 % recoverable, ranked first (glue: 10 %, scan: 10 %)
    assert "Mac dec@2K 100/50 (2.00)" in text                           # 1000 / 10 ms of kernels vs served 50
