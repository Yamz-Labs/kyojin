"""tools/roofline.py: vendor peak table matching, statistics, the reference-run minimums and a CPU dry run (one JSON line, checked kernels)."""
import importlib.util
import json
import os

import pytest

_P = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "roofline.py")
spec = importlib.util.spec_from_file_location("roofline_tool", _P)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


@pytest.mark.parametrize("name,arch,cores,want", [
    ("Apple M5 Ultra", "", 64, 1200.0), ("Apple M5 Max", "", None, 614.0), ("Apple M5", "", 10, 153.0),
    ("Apple M4 Max", "", 32, 410.0), ("Apple M4 Max", "", 40, 546.0), ("Apple M4 Pro", "", 20, 273.0), ("Apple M4", "", 10, 120.0),
    ("Apple M3 Max", "", 30, 300.0), ("Apple M3 Ultra", "", 80, 819.0), ("Apple M1", "", 8, 68.25),
    ("AMD Radeon Graphics", "gfx1151", None, 256.0), ("AMD Radeon 8060S", "", None, 256.0),
    ("NVIDIA GeForce RTX 3090 Ti", "", None, 1008.0), ("NVIDIA GeForce RTX 3090", "", None, 936.0), ("NVIDIA GeForce RTX 4090", "", None, 1008.0),
    ("NVIDIA H100 PCIe", "", None, 2000.0), ("NVIDIA H100 80GB HBM3", "", None, 3350.0),
    ("Some Unknown GPU", "gfx9999", None, None), ("Apple M10", "", None, None),
])
def test_vendor_peak(name, arch, cores, want):
    pk, src = R.vendor_peak(name, arch, cores)
    assert pk == want and (src is None) == (want is None)


def test_stats_counts_bytes_and_flags_spread():
    r = R.stats([0.010, 0.011, 0.020], 1e9, 200.0)
    assert r["gbps_max"] == 100.0 and r["gbps_min"] == 50.0 and r["gbps_median"] == pytest.approx(90.91, abs=0.01)
    assert r["unstable"] and r["pct_peak_median"] == pytest.approx(45.5, abs=0.1) and r["pct_peak_max"] == 50.0
    s = R.stats([0.010] * 20, 2e9, None)
    assert s["gbps_median"] == 200.0 and not s["unstable"] and "pct_peak_median" not in s


def test_reference_minimums_enforced():
    for argv in (["--gib", "1"], ["--iters", "5"], ["--warmup-s", "0.5"]):
        with pytest.raises(SystemExit) as e:
            R.main(argv)
        assert e.value.code == 2


def test_cpu_dry_run_torch(capsys):
    pytest.importorskip("torch")
    assert R.main(["--dry-run", "--backend", "torch"]) == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["tool"] == "roofline" and line["dry_run"] and line["ok"] and line["backend"] == "torch-cpu"
    assert set(line["kernels"]) == {"read", "copy", "write"}
    k = line["kernels"]
    assert k["copy"]["bytes"] == 2 * k["read"]["bytes"] == 2 * line["buffer_bytes"] and all(v["check_ok"] for v in k.values())


def test_m5_ultra_peak_is_the_primary_apple_source():
    pk, src = R.vendor_peak("Apple M5 Ultra", "", 64)
    assert pk == 1200.0 and src.startswith("primary: https://support.apple.com/en-us/128107")


def test_cpu_dry_run_mlx_reports_read_and_mx_sum(capsys):
    pytest.importorskip("mlx.core")
    assert R.main(["--dry-run", "--backend", "mlx"]) == 0
    line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert line["ok"] and set(line["kernels"]) == {"read", "read_mx_sum", "copy", "write"} and line["methods"]["read_mx_sum"] == "mx.sum"
    assert line["ceiling_gbps"] == max(line["kernels"][k]["gbps_median"] for k in ("read", "read_mx_sum", "copy")) and line["version"] == 3


def test_write_suspect_flags_a_fill_under_half_the_copy(monkeypatch, capsys):
    """fake kernels with fixed timings: copy moves 2 x bytes in 1 ms, write 1 x bytes in 2 ms (25 % of copy GB/s) -> flagged; 1 ms -> not"""
    def fake_run(a, n):
        k = {name: (lambda name=name: None, (2 if name == "copy" else 1) * n * 4) for name in ("read", "copy", "write")}
        return k, (lambda: None), (lambda name: True), {"backend": "fake", "device_name": "x", "arch": "", "gpu_cores": None, "methods": {}}
    for write_ms, want in ((2.0, True), (1.0, False)):
        times = {"read": 1.0, "copy": 1.0, "write": write_ms}
        monkeypatch.setattr(R, "pick_backend", lambda b: "torch")
        monkeypatch.setattr(R, "run_torch", fake_run)
        order = iter(["read", "copy", "write"])
        monkeypatch.setattr(R, "bench", lambda fn, sync, w, it, _o=order: ([times[next(_o)] / 1e3] * it, 1))
        assert R.main(["--dry-run", "--backend", "torch"]) == 0
        line = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert line["write_suspect"] is want


@pytest.mark.skipif(__import__("shutil").which("xcrun") is None, reason="needs the Xcode Metal toolchain (compile only, no GPU)")
def test_read_reduce_metal_source_compiles(tmp_path):
    """the MLX read-reduce body inside the signature mx.fast.metal_kernel generates (offline compile with xcrun metal; nothing runs)"""
    import subprocess
    if subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture_output=True).returncode != 0:
        pytest.skip("no metal compiler")
    src = tmp_path / "rr.metal"
    src.write_text("#include <metal_stdlib>\nusing namespace metal;\n[[kernel]] void roofline_read(const device float* src [[buffer(0)]], "
                   "const device uint64_t* nv [[buffer(1)]], device float* out [[buffer(2)]], uint3 thread_position_in_grid [[thread_position_in_grid]], "
                   "uint3 threads_per_grid [[threads_per_grid]], uint thread_index_in_simdgroup [[thread_index_in_simdgroup]], "
                   "uint threads_per_simdgroup [[threads_per_simdgroup]]) {" + R._READ + "}\n")
    p = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "-c", str(src), "-o", str(tmp_path / "rr.air")], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]


def _fake_main(monkeypatch, capsys, ms):
    """main() over fake torch kernels with fixed per-iteration times (ms per kernel); copy moves 2 x the bytes"""
    def fake_run(a, n):
        k = {name: (lambda: None, (2 if name == "copy" else 1) * n * 4) for name in ms}
        return k, (lambda: None), (lambda name: True), {"backend": "fake", "device_name": "x", "arch": "", "gpu_cores": None, "methods": {}}
    monkeypatch.setattr(R, "pick_backend", lambda b: "torch")
    monkeypatch.setattr(R, "run_torch", fake_run)
    order = iter(list(ms))
    monkeypatch.setattr(R, "bench", lambda fn, sync, w, it, _o=order: ([ms[next(_o)] / 1e3] * it, 1))
    assert R.main(["--dry-run", "--backend", "torch", "--kernels", ",".join(ms)]) == 0
    return json.loads(capsys.readouterr().out.strip().splitlines()[-1])


def test_ceiling_takes_copy_when_read_is_slower_and_flags_read(monkeypatch, capsys):
    line = _fake_main(monkeypatch, capsys, {"read": 3.0, "copy": 1.0, "write": 1.0})       # read 1/6 of the copy's GB/s
    assert line["ceiling_kernel"] == "copy" and line["ceiling_gbps"] == line["kernels"]["copy"]["gbps_median"]
    assert line["read_suspect"] is True and line["write_suspect"] is False


def test_ceiling_takes_read_when_it_beats_copy(monkeypatch, capsys):
    line = _fake_main(monkeypatch, capsys, {"read": 0.45, "copy": 1.0, "write": 0.5})      # read 1.11x the copy's GB/s
    assert line["ceiling_kernel"] == "read" and line["read_suspect"] is False
    assert line["ceiling_gbps"] == line["kernels"]["read"]["gbps_median"]


def test_spec_and_long_ctx_compressed_kv_ceilings():
    assert R.spec_ceiling(70.3, 3.31) == pytest.approx(70.3 * 3.31, rel=1e-6)
    assert R.spec_ceiling(70.3, None) is None
    assert R.kv_compression_factor("fp16") == 1.0
    assert R.kv_compression_factor("tq k4v4 sink4 window256", head_dim=256) == pytest.approx((8 + 32 / 256) / 32, rel=1e-6)
    assert R.kv_compression_factor("k4v4") == pytest.approx(9.0 / 32.0, rel=1e-6)
    # Long-ctx compressed KV raises BW ceiling above fp16-KV floor
    fp16_c = R.decode_bw_ceiling(256.0, 4.0, ctx_tokens=262144, kv_bytes_per_tok_fp16=32768)
    k4_c = R.decode_bw_ceiling(256.0, 4.0, ctx_tokens=262144, kv_bytes_per_tok_fp16=32768, kv_format="k4v4")
    assert fp16_c < 25.0 and k4_c > 35.0
    adj = R.adjust_long_ctx_ceiling(fp16_c, 256.0, 4.0, 262144, kv_format="k4v4")
    assert adj == pytest.approx(k4_c, rel=1e-4)


def test_ceiling_helper_max_of_read_mx_sum_copy_and_none():
    m = lambda v: {"gbps_median": v}
    assert R.ceiling({"read": m(346.0), "read_mx_sum": m(1005.0), "copy": m(1072.0), "write": m(2000.0)}) == {"ceiling_gbps": 1072.0, "ceiling_kernel": "copy"}
    assert R.ceiling({"read": m(346.0), "read_mx_sum": m(1100.0)}) == {"ceiling_gbps": 1100.0, "ceiling_kernel": "read_mx_sum"}
    assert R.ceiling({"write": m(900.0)}) == {"ceiling_gbps": None, "ceiling_kernel": None}


def test_read_kernel_has_four_independent_accumulators_and_cli_knobs():
    assert all(f"a{i} += s4[i" in R._READ for i in range(4)) and "i += 4 * st" in R._READ
    assert R.READ_THREADS == 1 << 22 and R.READ_TG == 1024
