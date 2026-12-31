"""EXL3 half-integer K (K = KA + 0.5, trellis width 8 * k2 with odd k2) on the MLX paths.

`w // 16` read K = 2.5 (w = 40) as 2 and decoded garbage (relL2 1.46 on DS4.1 layers 18-25 routed experts). Here:
  * exl3_k2_from_width refuses what is not a width (ValueError naming the tensor);
  * the generated Metal windows, evaluated in Python, read the exact bits of kyojin_core/graph/exl3_layout.py (every ring position of random tiles);
  * integer-K Metal sources are byte-identical to the integer-only generators (golden sha256 below, taken before the half-K change);
  * Metal (when the real pack is on disk): Exl3Linear on a K=2.5 and a K=3.0 tensor against the torch reference.
"""
import hashlib
import json
import os
import re

import numpy as np
import pytest

from kyojin_core.ext.mlx import metal_src as S
from kyojin_core.graph import exl3_layout as FR
from kyojin_core.ref.exl3_k import HalfK, code_of, exl3_k2_from_width, exl3_k_from_width, k_of_code, tbits


def test_width_helper():
    assert exl3_k2_from_width(48) == 6 and exl3_k2_from_width(40) == 5 and exl3_k2_from_width(16) == 2 and exl3_k2_from_width(128) == 16
    assert exl3_k_from_width(48) == 3 and isinstance(exl3_k_from_width(48), int)
    k = exl3_k_from_width(40)
    assert isinstance(k, HalfK) and float(k) == 2.5 and k.k2 == 5 and tbits(k) == 5 and tbits(3) == 3
    assert code_of(k) == 133 and code_of(3) == 3 and k_of_code(133) == k and k_of_code(3) == 3 and str(k) == "133"
    for bad in (41, 36, 12, 8, 136, 0):
        with pytest.raises(ValueError, match="layers.20.ffn.experts.0.w1"):
            exl3_k2_from_width(bad, "layers.20.ffn.experts.0.w1")
    with pytest.raises(TypeError):
        int(k)


def _ex(x, off, n):
    return (x >> off) & ((1 << n) - 1)


def _ins(base, v, off, n):
    m = ((1 << n) - 1) << off
    return (base & ~m & 0xFFFFFFFF) | ((v << off) & m)


def _cexpr(e):
    """C expression of the generated Metal -> Python (u suffixes, ternaries)."""
    e = re.sub(r"\b(0x[0-9a-fA-F]+|\d+)u\b", r"\1", e)
    m = re.match(r"^(\w+)\[(.*) >= TW \? (.*) - TW : (.*)\]$", e)       # tp[a >= TW ? a - TW : a]
    if m:
        a = m.group(2)
        return f"{m.group(1)}[({a}) - TW if ({a}) >= TW else ({a})]"
    return re.sub(r"\(([^()]*)\) \? (\S+) : (\S+)", r"(\2 if \1 else \3)", e)


def _emulate_run(words, K, g):
    """The 32 window values the generated Metal gives run g of a tile (u32 words), by evaluating its own expressions."""
    TW = len(words)
    env = {"g": g, "TW": TW, "wprev": ((g * K.k2 >> 1) + TW - 1) % TW, "tp": words,
           "extract_bits": _ex, "insert_bits": _ins}
    loads, unpack = S.gen_loads(K)
    for v, _, e in loads:
        env[v] = eval(_cexpr(e), env)
    for line in unpack:
        for stmt in line.replace("const uint ", "").rstrip(";").split(", "):
            name, expr = stmt.split(" = ", 1)
            env[name.strip()] = eval(_cexpr(expr), env) & 0xFFFFFFFF
    mids, srcs = S.gen_windows(K)
    for mline in mids:
        name, expr = mline.replace("uint ", "").rstrip(";").split(" = ", 1)
        env[name] = eval(_cexpr(expr), env)
    return [eval(_cexpr(x), env) for x in srcs]


@pytest.mark.parametrize("k2", [3, 5, 7, 9, 11])
def test_windows_match_reference_layout(k2):
    K = HalfK(k2 / 2)
    starts, L, bpb = FR.tile_layout(float(K))
    assert bpb == 8 * k2 and L == 16 * bpb
    rng = np.random.default_rng(k2)
    tr = rng.integers(-32768, 32768, size=8 * k2, dtype=np.int16)               # one tile: [16, 16, 8 * k2] holds 8 * k2 int16 per 16x16 tile
    words = [int(x) for x in tr.view(np.uint32)]
    assert len(words) == 4 * k2
    bits = "".join(format(w, "032b") for w in words)

    def ref(p):
        s = int(starts[p])
        return int("".join(bits[(s + i) % L] for i in range(16)), 2)

    for g in range(8):
        got = _emulate_run(words, K, g)
        for j in range(32):
            assert got[j] == ref(32 * g + j), (k2, g, j)


_GOLDEN = {}


def _src_digest(K):
    parts = [S.decode_source(K), S.gemv_source(K, 1, True, "mul1"), S.gemv_source(K, 4, False, "mul1"), S.gemv_source(K, 4, True, "mul1", half=False)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def test_integer_sources_unchanged():
    gold = json.load(open(os.path.join(os.path.dirname(__file__), "golden", "exl3_int_src.json"))) if os.path.exists(os.path.join(os.path.dirname(__file__), "golden", "exl3_int_src.json")) else None
    if gold is None:
        pytest.skip("no golden")
    for K in range(1, 9):
        assert _src_digest(K) == gold[str(K)], K


PACK = os.path.expanduser("~/models/ds41-1214-derisked-mia-exl3-2.9/")


def _raw(k, idx):
    from safetensors import safe_open
    return safe_open(PACK + idx[k], "pt").get_tensor(k)


@pytest.mark.skipif(not os.path.isdir(PACK), reason="DS4.1 EXL3 pack not on disk")
@pytest.mark.parametrize("pre,k2,limit", [("layers.2.ffn.experts.0.w1", 6, 5e-3), ("layers.20.ffn.experts.0.w1", 5, 1e-2)])
def test_exl3_linear_real_tensor(pre, k2, limit):
    import mlx.core as mx
    torch = pytest.importorskip("torch")
    from kyojin_core.ext.mlx.exl3_linear import Exl3Linear
    from kyojin_core.ref import exl3
    idx = json.load(open(PACK + "model.safetensors.index.json"))["weight_map"]
    t = {f"{pre}.{s}": _raw(f"{pre}.{s}", idx) for s in ("trellis", "suh", "svh", "mul1")}
    W = exl3.dequant_group(t, pre, torch.float32).T.contiguous().numpy()
    m = lambda a: mx.array(a.numpy())
    lin = Exl3Linear(m(t[f"{pre}.trellis"]), m(t[f"{pre}.suh"]), m(t[f"{pre}.svh"]), cb="mul1")
    assert lin.K == k2 / 2
    torch.manual_seed(0)
    x = torch.randn(4, W.shape[1])
    y_ref = x.numpy().astype(np.float64) @ W.T.astype(np.float64)
    y = np.array(lin(mx.array(x.numpy()).astype(mx.float16)).astype(mx.float32))
    assert np.linalg.norm(y - y_ref) / np.linalg.norm(y_ref) < limit


@pytest.mark.skipif(not os.path.isdir(PACK), reason="DS4.1 EXL3 pack not on disk")
@pytest.mark.parametrize("rows", [1, 6, 200])
def test_moe_gather_and_prefill_ragged_half_k(rows):
    """Ragged stack of experts K = 2.5 / 3.0 / 2.5 / 3.0 (layers 20, 2, 20, 2; twice): MoeGather (decode GEMV) and MoePrefill (fused NAX pass, and the decode +
    gather_mm group path)."""
    import mlx.core as mx
    torch = pytest.importorskip("torch")
    from kyojin_core.ext.mlx import exl3_moe_experts as EM
    from kyojin_core.ext.mlx import moe as M
    from kyojin_core.ext.mlx import moe_prefill as MP
    from kyojin_core.ref import exl3
    idx = json.load(open(PACK + "model.safetensors.index.json"))["weight_map"]
    src = [(20, 0), (2, 0), (20, 1), (2, 1)] * 2        # 8 experts: MLX passes arrays of < 8 elements in the constant address space (never the case for a real stack)
    per, W = {"w1": {}, "w2": {}, "w3": {}}, {"w1": [], "w2": [], "w3": []}
    for e, (layer, ex) in enumerate(src):
        for w in per:
            pre = f"layers.{layer}.ffn.experts.{ex}.{w}"
            t = {f"{pre}.{s}": _raw(f"{pre}.{s}", idx) for s in ("trellis", "suh", "svh", "mul1")}
            per[w][e] = {"trellis": t[f"{pre}.trellis"].numpy(), "suh": t[f"{pre}.suh"].numpy(), "svh": t[f"{pre}.svh"].numpy()}
            W[w].append(exl3.dequant_group(t, pre, torch.float32).T.contiguous().double())      # [out, in]
    stacks = {w: EM.stack_experts(per[w], "mul1") for w in per}
    assert [float(k) for k in stacks["w1"].ks] == [2.5, 3.0] and [type(k).__name__ for k in stacks["w1"].ks] == ["HalfK", "int"]
    topk = 2
    moe = M.MoeGather(stacks["w1"], stacks["w3"], stacks["w2"], topk)
    torch.manual_seed(1)
    H = W["w1"][0].shape[1]
    x = torch.randn(rows, H)
    ids = torch.stack([torch.randperm(4)[:topk] for _ in range(rows)]).int()
    wts = torch.rand(rows, topk) + 0.5
    lim = moe.limit
    ref = torch.zeros(rows, H, dtype=torch.float64)
    for r in range(rows):
        for j in range(topk):
            e = int(ids[r, j])
            g, u = W["w1"][e] @ x[r].double(), W["w3"][e] @ x[r].double()
            a = torch.nn.functional.silu(g.clamp(max=lim)) * u.clamp(-lim, lim)
            ref[r] += float(wts[r, j]) * (W["w2"][e] @ a)
    xm, im, wm = mx.array(x.numpy()).astype(mx.float16), mx.array(ids.numpy()), mx.array(wts.numpy())
    for name, fn in ((("gather", moe),) if rows <= 6 else ()) + (("fused", MP.MoePrefill(moe, fused=True)), ("group", MP.MoePrefill(moe, fused=False))):
        with mx.stream(mx.gpu):                 # tests/mlx/conftest.py pins the CPU, whose GatherMM is f32-only
            y = np.array(fn(xm, im, wm).astype(mx.float32)).astype(np.float64)
        rel = np.linalg.norm(y - ref.numpy()) / np.linalg.norm(ref.numpy())
        print(f"MOE {name} rows={rows} relL2={rel:.3e}")
        assert rel < 2e-2, (name, rel)
