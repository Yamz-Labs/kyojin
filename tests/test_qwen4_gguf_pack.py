"""Qwen4-35B-A3B GGUF pack facts (real file; skipped when absent): arch id, trunk expert types inside the CUDA / MLX grouped kernels' set,
and the PLE row table (Q4_0, 128 values per row) read row by row on the host (the 14 GB table never goes to the GPU) = an independent Q4_0 decode."""
import os
import re

import numpy as np
import pytest

from kyojin_core.weights import ggml
from kyojin_core.weights import ggml_dequant as FG

P = os.environ.get("KYOJIN_QWEN4_Q3_GGUF", os.path.expanduser("~/models/qwen4-35b-a3b/gguf/Qwen4-35B-A3B-Q3_K_M.gguf"))
pytestmark = pytest.mark.skipif(not os.path.exists(P), reason="Qwen4 Q3_K_M GGUF absent")
KERNEL_TYPES = {"Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS"}


@pytest.fixture(scope="module")
def hdr():
    with open(P, "rb") as f:
        buf = f.read(64 << 20)
    ver, kv, ts, end = ggml.parse_header(buf)
    align = int(kv.get("general.alignment", 32))
    return kv, {n: (ne, t, off) for n, ne, t, off in ts}, -(-end // align) * align


def test_arch_and_trunk_expert_types(hdr):
    kv, ts, _ = hdr
    assert kv["general.architecture"] == "qwen4exp"
    n_trunk = int(kv["qwen4exp.block_count"]) - int(kv.get("qwen4exp.nextn_predict_layers", 0))
    for nm, (ne, t, off) in ts.items():
        m = re.match(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$", nm)
        if m and int(m.group(1)) < n_trunk:
            assert ggml.TYPES[t][0] in KERNEL_TYPES, (nm, ggml.TYPES[t][0])


def test_ple_table_rows_host_decode(hdr):
    _, ts, base = hdr
    ne, t, off = ts["per_layer_token_embd.weight"]
    dim = int(ne[0])
    assert ggml.TYPES[t][0] == "Q4_0" and dim % 32 == 0
    rb = dim // 32 * 18
    rows = [0, 1, 7, 12345, int(ne[1]) - 1]
    with open(P, "rb") as f:
        raw = np.stack([np.frombuffer(os.pread(f.fileno(), rb, base + off + r * rb), np.uint8) for r in rows])
    got = FG.dequant("Q4_0", raw, dim)
    want = np.zeros((len(rows), dim), np.float32)
    for i in range(len(rows)):
        for b in range(dim // 32):
            blk = raw[i, b * 18:(b + 1) * 18]
            d = np.frombuffer(blk[:2].tobytes(), np.float16)[0].astype(np.float32)
            q = blk[2:]
            want[i, b * 32:b * 32 + 16] = ((q & 15).astype(np.float32) - 8) * d
            want[i, b * 32 + 16:b * 32 + 32] = ((q >> 4).astype(np.float32) - 8) * d
    assert np.isfinite(got).all() and np.abs(got).max() > 0
    np.testing.assert_allclose(got, want, rtol=0, atol=0)


def test_trunk_layers_exclude_the_in_file_draft_block():
    from kyojin_core.ext.mlx import foreign_gguf as GF
    from kyojin_core.weights.ids import gguf_arch as A
    g = GF.GgufFile(P)
    try:
        cfg = A._cfg_qwen4exp(g, "qwen4exp")
        nx = int(g.kv.get("qwen4exp.nextn_predict_layers", 0))
        assert cfg["num_hidden_layers"] == int(g.kv["qwen4exp.block_count"]) - nx == len(cfg["layer_types"])
    finally:
        g.close()
