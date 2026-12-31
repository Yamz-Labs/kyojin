# SPDX-License-Identifier: MIT
"""EXL3 K = 1.5 / 3.5, per-expert intermediate width I_e and 2-matrix squared-ReLU experts: stack metadata and host packing (numpy), the torch
ExpertStack and the C++ source contract (CPU), Metal parity against the dequantized fp32 reference (tiny shapes, skipped without mlx)."""
import re
from pathlib import Path

import numpy as np
import pytest

from kyojin_core.weights.exl3_stack import K_DEC_OK, precheck_stack, read_ragged

ROOT = Path(__file__).resolve().parents[2]
H = 512
IES = (128, 512, 1024, 2048)


class _Part:
    def __init__(self, arr):
        self._arr, self.shape, self.dtype = arr, arr.shape, str(arr.dtype)

    def view(self):
        return self._arr


class _Ten:
    fmt = "exl3"

    def __init__(self, name, nin, nout, K, rng, scale=1.0):
        self.name, self.shape, self.meta = name, (nout, nin), {"codebook": "mul1"}
        tr = rng.integers(-32768, 32768, (nin // 16, nout // 16, int(16 * K)), dtype=np.int16)
        su, sv = ((rng.uniform(0.5, 1.0, n) * scale).astype(np.float16) for n in (nin, nout))
        self.parts = {"trellis": _Part(tr), "suh": _Part(su), "svh": _Part(sv), "mul1": _Part(np.zeros(1, np.int32))}


class _Proj:
    fmt = "stack"

    def __init__(self, ts):
        self.ts, self.n_experts = ts, len(ts)

    def __getitem__(self, e):
        return self.ts[int(e)]


def _experts(ies, ks, gated=True, seed=0, scale=(0.3, 0.3)):
    """[gate | None, up, down] projections; scale = (suh, svh) factor, kept small so the reference stays O(1)"""
    rng = np.random.default_rng(seed)
    mk = lambda n, nin, nout, e, K: _Ten(f"{n}{e}", nin, nout, K, rng, scale[0])
    g = [mk("g", H, i, e, ks[e % len(ks)]) for e, i in enumerate(ies)] if gated else None
    u = [mk("u", H, i, e, ks[e % len(ks)]) for e, i in enumerate(ies)]
    d = [mk("d", i, H, e, ks[(e + 1) % len(ks)]) for e, i in enumerate(ies)]
    return [None if t is None else _Proj(t) for t in (g, u, d)]


@pytest.mark.parametrize("K", [1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
@pytest.mark.parametrize("gated", [True, False])
def test_stack_metadata_and_ragged_packing(K, gated):
    assert int(2 * K) in K_DEC_OK
    g, u, d = _experts(IES, (K,), gated)
    st = precheck_stack(g, u, d, purpose="dec")
    n, h, i_max = st[:3]
    assert (n, h, i_max, st.i_max) == (4, H, 2048, 2048) and st.i_of.tolist() == list(IES) and st.i_of.dtype == np.int32
    assert not st.uniform_i and st.gated == gated and st[6] == [(K, K)]
    r = read_ragged(u.ts)
    assert r["nt"] == 128 and r["kt"] == H // 16 and r["nt_of"].tolist() == [i // 16 for i in IES] and "kt_of" not in r
    assert r["off"].tolist() == np.concatenate([[0], np.cumsum([H // 16 * (i // 16) * int(16 * K) // 2 for i in IES])]).tolist()
    for e, t in enumerate(u.ts):
        assert np.array_equal(r["buf"][r["off"][e]:r["off"][e + 1]].view(np.int16), t.parts["trellis"].view().reshape(-1))
        sv = r["svh"][e]
        assert np.array_equal(sv[:IES[e]], t.parts["svh"].view()) and not sv[IES[e]:].any()
    assert read_ragged(d.ts)["kt_of"].tolist() == [i // 16 for i in IES]


def test_stack_mixed_k_uniform_width_and_errors():
    g, u, d = _experts((512,) * 4, (1.5, 2.0, 2.5))
    st = precheck_stack(g, u, d)
    assert st.uniform_i and st[7] and st[6] == [(1.5, 2.0), (2.0, 2.5), (2.5, 1.5)]
    assert not {"kt_of", "nt_of"} & set(read_ragged(u.ts))
    g, u, d = _experts((128, 192), (2.0,))
    with pytest.raises(ValueError, match="not eligible"):
        precheck_stack(g, u, d, purpose="dec")
    g, u, d = _experts((256, 512), (2.0,))
    d.ts.reverse()
    with pytest.raises(ValueError, match="non-uniform d"):
        precheck_stack(g, u, d)


@pytest.mark.parametrize("gated", [True, False])
def test_torch_expert_stack_ragged(gated):
    torch = pytest.importorskip("torch")
    from kyojin_core.backends import exl3_kernels as EK
    from kyojin_core.graph import exl3_experts as XE
    g, u, d = _experts(IES, (1.5, 3.5), gated)
    stk = XE.ExpertStack(EK, g, u, d, "cpu")
    assert stk.I == 2048 and not stk.simple and stk.gated == gated
    assert stk.i_of.dtype == torch.int32 and stk.i_of.tolist() == list(IES)
    assert (stk.tabs["g"] is stk.tabs["u"]) == (not gated)
    for e, i in enumerate(IES):
        tr, su, sv = (t[e] for t in stk.slabs["u"])
        assert tuple(tr.shape[:2]) == (H // 16, i // 16) and su.numel() == H and sv.numel() == i
        assert stk.slabs["d"][1][e].numel() == i
    # the fused launches that assume one width and three matrices refuse it
    assert not XE.coop_eligible(object(), stk, 1, 4, 0.0, 0.0)
    assert not XE.grouped_supported(stk, object())
    assert XE.expert_rows(stk, torch.zeros(1, H), torch.zeros(1, 4, dtype=torch.long), None, None, 0.0) is None
    uni = XE.ExpertStack(EK, *_experts((512,) * 2, (2.0,)), "cpu")
    assert uni.simple and uni.i_of is None


def test_squared_relu_spellings():
    from kyojin_core.graph.moe_block import exl3_act, relu2_limit, split_act
    assert split_act("squared_relu") == split_act("relu2") == ("relu2_clamp", 0.0)
    assert relu2_limit("relu2_clamp@6") == 6.0
    assert exl3_act("relu2", gated=False) == ("relu2_clamp@0.0", 0.0, 0.0, 0.0)
    assert exl3_act("relu2_clamp@6", gated=False)[0] == "relu2_clamp@6"
    assert exl3_act("relu2", gated=True) is None


def test_native_source_contract():
    csrc = ROOT / "kyojin_core" / "ext" / "csrc"
    impl = (csrc / "quant" / "exl3_dec_impl.cuh").read_text()
    one = (csrc / "quant" / "comp_units" / "exl3_dec_moe.cu").read_text()
    for kb2 in (3, 7):
        assert f"KB2 = {kb2};" in impl and f"moe_gu_kernel_r<{kb2}," in impl and f"moe_down_kernel_r<{kb2}," in impl
        assert f"moe_gu_kernel<{kb2}," in one and f"moe_down_kernel<{kb2}," in one
        assert f"gemv_kernel<{kb2}, CB>" in (csrc / "quant" / "exl3_dec.cu").read_text()
    assert impl.count("a.i_of ? a.i_of[e]") + impl.count("a.i_of && valid && !sh ? a.i_of[e]") == 4      # every decode MoE kernel
    assert impl.count("moe_relu2(uh, a.act_limit)") == 2
    pf = (csrc / "quant" / "exl3_moe_prefill.cu").read_text()
    assert all(f"case 3: {m}(1, true)" in pf for m in ("PF7K", "MPW2_K", "MPW_K", "MPC_L"))
    bind = (csrc / "kyojin_bindings.cpp").read_text()
    assert bind.count('py::arg("i_of") = py::none(), py::arg("gated") = true') == 4      # decode, union, prefill, mixed prefill


def test_half_bit_windows_match_the_metal_reference():
    """Fmt<KB2>::send of exl3_dec_impl.cuh (end bit of weight p in the tile ring) = the run layout of the Metal decode, for 2K = 3 and 7"""
    S = pytest.importorskip("kyojin_core.ext.mlx.metal_src")
    from kyojin_core.ref.exl3_k import HalfK
    for kb2 in (3, 5, 7):
        ka = kb2 // 2
        send = lambda p: (p >> 4) * (16 * ka + 8) + ((p & 15) + 1) * ka + ((p & 15) + 1) // 2
        ends = S._half_ends(HalfK(kb2 / 2))
        assert [send(p) for p in range(len(ends))] == list(ends)


# ---- Metal parity ----------------------------------------------------------------------------------------------------------------------------------
def _mlx():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("no Metal device")
    return mx


def _dense(t):
    """fp32 [nout, nin] of one tensor"""
    from kyojin_core.ref.exl3 import CB_MUL1, dequant
    mx = _mlx()
    p = [mx.array(t.parts[k].view()) for k in ("trellis", "suh", "svh")]
    return np.array(dequant(*p, cb=CB_MUL1, out_dtype="float32"), np.float64).T


def _stack(mx, proj):
    from kyojin_core.ext.mlx.exl3_moe_experts import stack_experts
    return stack_experts({e: {k: v.view() for k, v in t.parts.items() if k != "mul1"} for e, t in enumerate(proj.ts)}, "mul1")


@pytest.mark.parametrize("K", [1.5, 3.5])
def test_metal_dense_half_bits(K):
    mx = _mlx()
    from kyojin_core.ext.mlx import kernels as KN
    t = _Ten("t", 512, 1024, K, np.random.default_rng(3), 0.14)                     # outputs of order 1
    x = np.random.default_rng(4).standard_normal((1, 512)).astype(np.float16)
    p = t.parts
    g = KN.Mul1Gemv(mx.array(p["trellis"].view()), mx.array(p["suh"].view()), mx.array(p["svh"].view()), rows=1,
                    out_dtype=mx.float32, cb="mul1")
    got = np.array(g(mx.array(x)))
    _close(got, x.astype(np.float64) @ _dense(t).T, 1e-3)


def _close(got, ref, rel_max):
    """relative L2 against the dequantized fp32 reference. The existing kernels sit at about 6.5e-4 (dense) and 1.8e-3 (three-projection MoE) at
    every K, 2.0 / 4.0 and uniform widths included, so an absolute 1e-3 is not the bar; a wrong width or bit layout gives a relative error near 1."""
    top = np.abs(ref).max()
    assert top > 0.05, ("the case must not be trivially zero", top)
    rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
    assert rel < rel_max, (rel, np.abs(got - ref).max(), top)


def _ref(g, u, d, x, ids, w, clamp):
    out = np.zeros_like(x, dtype=np.float64)
    for r in range(len(x)):
        for s, e in enumerate(ids[r]):
            up = _dense(u.ts[e]) @ x[r]
            if g is None:
                a = np.maximum(clamp * np.tanh(up / clamp) if clamp else up, 0.0) ** 2
            else:
                gv = _dense(g.ts[e]) @ x[r]
                a = np.minimum(gv, 10.0) / (1.0 + np.exp(-np.minimum(gv, 10.0))) * np.clip(up, -10.0, 10.0)
            out[r] += w[r, s] * (_dense(d.ts[e]) @ a)
    return out


SCALE = {True: (0.36, 0.36), False: (0.31, 0.31)}


@pytest.mark.parametrize("gated,clamp", [(True, 0.0), (False, 0.0), (False, 6.0)])
@pytest.mark.parametrize("ies", [IES * 2, (512,) * 8], ids=["ragged", "uniform"])
def test_metal_moe_parity(gated, clamp, ies):
    mx = _mlx()
    from kyojin_core.ext.mlx import moe as M
    g, u, d = _experts(ies, (1.5, 2.0, 2.5), gated, seed=7, scale=SCALE[gated])
    sg, su, sd = (None if p is None else _stack(mx, p) for p in (g, u, d))
    assert (su.i_of is None) == (len(set(ies)) == 1)
    topk = 3
    kw = dict(limit=10.0) if gated else dict(limit=clamp or 1e30, act="relu2_clamp")
    m = M.MoeGather(sg if gated else su, su if gated else None, sd, topk, **kw)
    rng = np.random.default_rng(11)
    for rows, prefill in ((1, False), (4, False), (8, False), (32, True)):
        x = rng.standard_normal((rows, H)).astype(np.float16) * np.float16(0.25)
        ids = np.stack([rng.permutation(8)[:topk] for _ in range(rows)]).astype(np.int32)
        w = rng.uniform(0.1, 0.5, (rows, topk)).astype(np.float32)
        call = m.prefill if prefill and (gated or su.i_of is not None) else m      # the grouped GEMM prefill is gated only
        got = np.array(call(mx.array(x), mx.array(ids), mx.array(w)))
        ref = _ref(g, u, d, x.astype(np.float64), ids, w, clamp)
        _close(got, ref, 2.5e-3)


@pytest.mark.parametrize("gated", [True, False])
def test_mlx_experts_object_takes_ragged_stacks(gated):
    """the served object (graph/exl3_experts.Exl3MlxExperts): the gather route and the one-expert linear of a ragged pack"""
    mx = _mlx()
    from kyojin_core.backends.mlx_pack_backend import Exl3MlxExperts
    g, u, d = _experts(IES * 2, (1.5, 2.0), gated, seed=5, scale=SCALE[gated])
    stacks = {n: _stack(mx, p) for n, p in (("gate", g), ("up", u), ("down", d)) if p is not None}
    ex = Exl3MlxExperts(stacks=stacks, n_expert=8)
    rng = np.random.default_rng(2)
    act = "swiglu_clamp@10" if gated else "squared_relu"
    for rows in (1, 6):
        x = rng.standard_normal((rows, H)).astype(np.float16) * np.float16(0.25)
        ids = np.stack([rng.permutation(8)[:3] for _ in range(rows)]).astype(np.int32)
        w = rng.uniform(0.1, 0.5, (rows, 3)).astype(np.float32)
        got = ex(mx.array(x), mx.array(ids), mx.array(w), act=act)
        _close(np.array(got.astype(mx.float32)), _ref(g, u, d, x.astype(np.float64), ids, w, 0.0), 3e-3)
    one = ex.lin("up", 3)(mx.array(x[:1]))                                        # expert 3 is the widest, expert 0 the narrowest
    assert one.shape[-1] == 2048 and ex.lin("up", 0)(mx.array(x[:1])).shape[-1] == 128


@pytest.mark.parametrize("gated", [True, False])
def test_torch_routed_per_expert_fallback(monkeypatch, gated):
    """without a decode launch that reads i_of, ragged and 2-matrix stacks run expert by expert on their own shapes (exact, slower)"""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from kyojin_core import determinism
    from kyojin_core.backends import caps
    from kyojin_core.graph import exl3_experts as XE
    monkeypatch.setattr(caps, "on_accel", lambda x: True)
    monkeypatch.setattr(determinism, "_slot_sum_gpu", lambda y: (_ for _ in ()).throw(ImportError("cpu test tensor")))
    rng = np.random.default_rng(0)
    ies = (128, 256, 384)
    mats = {r: [torch.from_numpy((rng.standard_normal((i, H) if r != "down" else (H, i)) * 0.03).astype(np.float32)) for i in ies]
            for r in ("gate", "up", "down")}
    stacks = {r: SimpleNamespace(n_experts=3, role=r) for r in mats}
    ek = SimpleNamespace(_is_exl3_stack=lambda t: t is not None, dec_moe_supported=lambda **k: False, _state=lambda be: None,
                         get_expert_stack=lambda be, *s, **k: None, grouped_dispatch=lambda *a, **k: None,
                         _expert_op=lambda be, mat, e, stk, proj: lambda x, st: (x.float() @ mats[mat.role][e].T).to(torch.float16))
    x = torch.from_numpy(rng.standard_normal((2, H)).astype(np.float16))
    sel = torch.tensor([[0, 2], [1, 2]])
    w = torch.tensor([[0.5, 0.25], [0.75, 0.5]])
    kw = dict(act="silu", gate=stacks["gate"], up=stacks["up"]) if gated else dict(act="relu2_clamp@6", gate_up=stacks["up"])
    y = XE.routed(ek, None, x, sel, w, n_expert=3, down=stacks["down"], **kw)
    ref = torch.zeros(2, H)
    for r in range(2):
        for s in range(2):
            e = int(sel[r, s])
            u = mats["up"][e] @ x[r].float()
            a = torch.nn.functional.silu(mats["gate"][e] @ x[r].float()) * u if gated else torch.relu(6 * torch.tanh(u / 6)) ** 2
            ref[r] += w[r, s] * (mats["down"][e] @ a)
    assert y is not None and torch.linalg.norm(y.float() - ref) / torch.linalg.norm(ref) < 5e-3


# ---- end to end: a mini HF-spelled hybrid EXL3 pack (config.json + index + MTP sidecar) through the loader, both binders and both runtimes -----------------
HE, HL, HF_, VOC = 256, 128, 256, 256                 # model, latent, dense FFN widths, vocabulary
NE, E_IES, E_KS = 8, (128, 256), (1.5, 2.0, 2.5)


def _hf_pack(tmp_path):
    """-> {canonical linear stem: _Ten}; per-expert w1 [I_e, HL], w2 [HL, I_e]"""
    import json

    from tests.weights.synth import write_st
    from tests.weights.test_m293_wide_hybrid_hf_exl3 import TEXT, hf_name
    rng, src, main, side = np.random.default_rng(9), {}, {}, {}

    def lin(stem, nin, nout, K, out=main, key=None):
        t = src[stem] = _Ten(stem, nin, nout, K, rng, 0.5 if ".experts." in stem else 0.3)
        key = key or hf_name(stem + ".weight", "M-*E")[:-len(".weight")]
        for leaf, dt in (("trellis", "I16"), ("suh", "F16"), ("svh", "F16"), ("mul1", "I32")):
            a = t.parts[leaf].view()
            out[f"{key}.{leaf}"] = (dt, () if leaf == "mul1" else a.shape, a.tobytes())

    lin("layers.1.ffn.ffn.w1", HE, HF_, 3.5)
    lin("layers.1.ffn.ffn.w2", HF_, HE, 3.5)
    lin("layers.2.shared_experts.w1", HE, HF_, 3.5)
    lin("layers.2.shared_experts.w2", HF_, HE, 3.5)
    lin("layers.2.routed_expert_down_proj", HE, HL, 3.5)
    lin("layers.2.routed_expert_up_proj", HL, HE, 3.5)
    lin("output", HE, VOC, 6.0)
    for pre, out in (("layers.2.experts", main), ("mtp_layers.0.experts", side)):
        for e in range(NE):
            for w, nin, nout in (("w1", HL, E_IES[e % 2]), ("w2", E_IES[e % 2], HL)):
                stem = f"{pre}.{e}.{w}"
                lin(stem, nin, nout, E_KS[(e + (w == "w2")) % 3], out, stem if out is side else None)
    write_st(str(tmp_path / "model.safetensors"), main)
    write_st(str(tmp_path / "model-mtp.safetensors"), side)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "model.safetensors" for k in main}}))
    text = dict(TEXT, hybrid_layer_pattern="M-*E", hidden_size=HE, intermediate_size=HF_, moe_num_experts=NE, moe_num_experts_per_tok=3,
                moe_expert_hidden_dim=256, moe_expert_latent_dim=HL, vocab_size=VOC, moe_packed_mxfp4=False)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "nemochonk", "text_config": text,
                                                      "quantization_config": {"quant_method": "exl3", "codebook": "mul1", "per_expert_hidden_dim": True}}))
    return src


def _routed_ref(src, pre, x, ids, w, clamp):
    mats = {r: [_dense(src[f"{pre}.{e}.{r}"]) for e in range(NE)] for r in ("w1", "w2")}
    out = np.zeros((x.shape[0], HL))
    for row in range(x.shape[0]):
        for s, e in enumerate(ids[row]):
            u = mats["w1"][e] @ x[row]
            u = clamp * np.tanh(u / clamp)
            out[row] += w[row, s] * (mats["w2"][e] @ np.maximum(u, 0) ** 2)
    return out


def _inputs(rows, width, seed=4):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, width)).astype(np.float16) * np.float16(0.25)
    ids = np.stack([rng.permutation(NE)[:3] for _ in range(rows)]).astype(np.int64)
    return x, ids, rng.uniform(0.1, 0.5, (rows, 3)).astype(np.float32)


EXPERT_NAMES = ("layers.2.experts", "mtp_layers.0.experts")


def test_e2e_mlx_binds_and_runs_the_hf_pack(tmp_path):
    mx = _mlx()
    from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts, Exl3MlxLinear
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    src = _hf_pack(tmp_path)
    W = MlxPackWeights(str(tmp_path), family="mistral_large5")
    for stem, t in src.items():
        if ".experts." in stem:
            continue
        obj = W(stem + ".weight")
        assert isinstance(obj, Exl3MlxLinear), stem
        x = _inputs(2, obj.kin, seed=6)[0]
        _close(np.array(obj(mx.array(x)).astype(mx.float32)), x.astype(np.float64) @ _dense(t).T, 2e-3)
    for pre in EXPERT_NAMES:
        ex = W(pre + ".up.weight")
        assert isinstance(ex, Exl3MlxExperts) and ex.n_expert == NE
        for rows in (1, 8, 32):
            x, ids, w = _inputs(rows, HL)
            got = ex(mx.array(x), mx.array(ids.astype(np.int32)), mx.array(w), act="relu2_clamp@16")
            _close(np.array(got.astype(mx.float32)), _routed_ref(src, pre, x.astype(np.float64), ids, w, 16.0), 4e-3)


def test_e2e_torch_binds_the_hf_pack_and_dispatches_the_grouped_prefill(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from kyojin_core import ext as native
    from kyojin_core.backends import caps
    from kyojin_core.backends.torch_serve import dense_or_raw
    from kyojin_core.graph import exl3_experts as XE
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.weights import open_weights
    import json

    from tests.models import test_mistral5_serve as S
    src = _hf_pack(tmp_path)
    (tmp_path / "tekken.json").write_text(json.dumps(S._tekken()))
    pk = load_pack(str(tmp_path), "cpu")                            # graph, params and MTP from the HF spelling; no torch CPU kernel reads EXL3
    # the CUDA / ROCm binder (backends/torch_serve.dense_or_raw), on the CPU device: per-expert tensors as stored, no dense stack
    wt = dense_or_raw(open_weights(str(tmp_path), family="mistral_large5"), "cpu", pk.graph, pk.backend)
    bound = {pre: (wt(pre + ".up.weight"), wt(pre + ".down.weight")) for pre in EXPERT_NAMES}
    for up, down in bound.values():
        assert up.fmt == down.fmt == "stack" and up.n_experts == down.n_experts == NE and XE.is_exl3_stack(up) and XE.is_exl3_stack(down)

    calls = []

    def exl3_moe_prefill_wmma(*a, **k):
        calls.append((a, k))
        a[1].zero_()

    exl3_moe_prefill_wmma.__doc__ = "exl3_moe_prefill_wmma(..., i_of: Optional[Tensor] = None, gated: bool = True)"
    def exl3_moe_prefill_wmma_mixed(*a, **k):                        # mixed K: the pack's experts
        exl3_moe_prefill_wmma(*a, **k)

    exl3_moe_prefill_wmma_mixed.__doc__ = exl3_moe_prefill_wmma.__doc__
    ext = SimpleNamespace(exl3_moe_prefill_wmma=exl3_moe_prefill_wmma, exl3_moe_prefill_wmma_mixed=exl3_moe_prefill_wmma_mixed)

    def sort(flat, buckets, cache):
        return torch.argsort(flat, stable=True), torch.cat([torch.zeros(1, dtype=torch.long), torch.bincount(flat, minlength=buckets).cumsum(0)])

    monkeypatch.setattr(caps, "on_accel", lambda x: True)
    monkeypatch.setattr(native, "has_native_ext", lambda: True)
    monkeypatch.setattr(XE, "sorter", lambda: sort)
    monkeypatch.setattr(XE.kext, "load_ext", lambda: ext)
    st = {"kernel": 0}
    ek = SimpleNamespace(caps=caps, _state=lambda owner: st, _precheck_raw_stack=precheck_stack,
                         grouped_supported=lambda stk, e: XE.takes_ragged(e, "exl3_moe_prefill_wmma"))
    ek.get_expert_stack = lambda owner, g, u, d, purpose: XE.get_stack(ek, "cpu", g, u, d, purpose)
    ek.grouped_situ = lambda *a, **k: XE.grouped_situ(ek, *a, **k)
    monkeypatch.setattr(XE, "dev_of", lambda owner: torch.device("cpu"))
    up, down = bound["layers.2.experts"]
    x, ids, w = _inputs(16, HL)
    y = XE.grouped_dispatch(ek, None, torch.from_numpy(x), torch.from_numpy(ids), torch.from_numpy(w), None, up, down, act_limit=16.0)
    assert y is not None and y.shape == (16, HL), st.get("moe_pf_err")
    (a, k), = calls
    assert k["gated"] is False and k["i_of"].dtype == torch.int32 and k["i_of"].tolist() == [E_IES[e % 2] for e in range(NE)]
    stk = XE.get_stack(ek, "cpu", None, up, down, "prefill")
    assert stk.I == 256 and all(torch.equal(p, q) for p, q in zip(stk.tabs["g"], stk.tabs["u"]))      # no second copy of the up slab
    for e in range(NE):
        for proj, role in (("u", "w1"), ("d", "w2")):
            assert np.array_equal(stk.slabs[proj][0][e].numpy(), src[f"layers.2.experts.{e}.{role}"].parts["trellis"].view())


def test_grouped_prefill_source_contract():
    """the grouped GEMM takes per-expert extents on both builds, the activation pass has the 2-matrix branch, both entries are bound"""
    src = (ROOT / "kyojin_core/ext/csrc/quant/exl3_moe_prefill.cu").read_text()
    assert src.count("const int* __restrict__ n_of") == 2                     # mpw2 (ROCm) and mpc (CUDA) kernels
    assert not re.search(r"mpw2_gemm_kernel<[^;]*?\(MPW_ARGS\)", src)         # every mpw2 launch passes the extents
    assert "if (n0 >= n_ext) return;" in src and "if (i_of && blk * 128 >= i_of[e]) return;" in src
    assert src.count("const int nproj = gated ? 2 : 1;") == 2                 # one-K and mixed-K entries


def test_device_plan_exl3_decode_verdicts(monkeypatch):
    """device_plan.exl3_decode (ROCm) and exl3_decode_node (CUDA) accept SwiGLU and 2-matrix relu2 stacks, and reject unbuilt K"""
    pytest.importorskip("torch")
    from types import SimpleNamespace
    from kyojin_core.backends import exl3_kernels as EK
    from kyojin_core.graph import device_plan as DP, exl3_experts as XE

    stk_ok = SimpleNamespace(dec_ok=True, simple=False, groups=[(1.5, 2.0)])
    stk_bad = SimpleNamespace(dec_ok=True, simple=False, groups=[(3.5, 3.5)])
    cur_stk = [stk_ok]
    monkeypatch.setattr(EK, "dec_moe_supported", lambda **k: True)
    monkeypatch.setattr(EK, "_all_stack", lambda *ts: all(t is not None for t in ts))
    monkeypatch.setattr(EK, "get_expert_stack", lambda be, g, u, d, purpose="dec": cur_stk[0])
    monkeypatch.setattr(XE, "decode_built", lambda stk: stk is stk_ok)

    be = SimpleNamespace(dev="cuda")
    w = SimpleNamespace(fmt="stack")
    weights = lambda name: w

    n_swi = SimpleNamespace(params={"act": "swiglu"}, weights={"gate": "g", "up": "u", "down": "d"})
    n_r2 = SimpleNamespace(params={"act": "relu2_clamp@16"}, weights={"up": "u", "down": "d"})
    assert DP.exl3_decode(be, n_swi, "swiglu", 0.0, None, w, weights) is True
    assert DP.exl3_decode_node(be, n_swi, weights) is True
    assert DP.exl3_decode(be, n_r2, "relu2_clamp@16", 0.0, None, w, weights) is True
    assert DP.exl3_decode_node(be, n_r2, weights) is True

    cur_stk[0] = stk_bad
    assert DP.exl3_decode(be, n_swi, "swiglu", 0.0, None, w, weights) is False
    assert DP.exl3_decode_node(be, n_swi, weights) is False
    assert DP.exl3_decode(be, n_r2, "relu2_clamp@16", 0.0, None, w, weights) is False
    assert DP.exl3_decode_node(be, n_r2, weights) is False


def test_exl3_concat_op_parity():
    """Exl3ConcatOp (row-concatenated composite EXL3 weight) matches dense concatenation and has no .parts for sibling merge"""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from kyojin_core.graph import exl3_block as XB

    torch.manual_seed(0)
    w0, w1 = torch.randn(32, 64), torch.randn(48, 64)

    class _Child:
        def __init__(self, w):
            self.w, self.nout, self.kin, self.dev = w, w.shape[0], w.shape[1], "cpu"
        def __call__(self, x, st, wide=False):
            return (x.float() @ self.w.T).to(torch.float32 if wide else x.dtype)

    kids = {"0": SimpleNamespace(name="c0"), "1": SimpleNamespace(name="c1")}
    comp = SimpleNamespace(name="gdn.qkv", parts=kids, meta={"concat": True})
    ops = {"c0": _Child(w0), "c1": _Child(w1)}
    st = {"lin": {}}
    ek = SimpleNamespace(Exl3Bound=type("_B", (), {}), _state=lambda owner: st, _op=lambda owner, w, tag="": ops[w.name])
    op = XB.bind_op(ek, SimpleNamespace(dev="cpu"), comp)
    assert isinstance(op, XB.Exl3ConcatOp) and op.nout == 80 and op.kin == 64 and not hasattr(op, "parts")
    x = torch.randn(3, 64, dtype=torch.float16)
    got = op(x, st)
    ref = (x.float() @ torch.cat([w0, w1], dim=0).T).to(torch.float16)
    assert torch.allclose(got, ref, atol=1e-2, rtol=1e-2)


def test_grouped_mixed_k_layers_sharing_a_cache_keep_their_own_expert_groups(monkeypatch):
    """two layers with the same E and G but different expert -> K maps, one shared scratch cache: each launch gets its own eg / gsz"""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from kyojin_core.backends import caps, host_copy
    from kyojin_core import ext as native
    from kyojin_core.graph import exl3_experts as XE

    calls, st = [], {"kernel": 0}
    ext = SimpleNamespace(exl3_moe_prefill_wmma=None, exl3_moe_prefill_wmma_mixed=lambda *a, **k: (a[1].zero_(), calls.append(a)))

    def sort(flat, buckets, cache):
        return torch.argsort(flat, stable=True), torch.cat([torch.zeros(1, dtype=torch.long), torch.bincount(flat, minlength=buckets).cumsum(0)])

    monkeypatch.setattr(caps, "on_accel", lambda x: True)
    monkeypatch.setattr(host_copy, "lossy", lambda device: False)                     # "on accelerator" is faked: no CUDA copy probe
    monkeypatch.setattr(native, "has_native_ext", lambda: True)
    monkeypatch.setattr(XE, "sorter", lambda: sort)
    monkeypatch.setattr(XE.kext, "load_ext", lambda: ext)
    monkeypatch.setattr(XE, "dev_of", lambda owner: torch.device("cpu"))
    ek = SimpleNamespace(caps=caps, _state=lambda owner: st, _precheck_raw_stack=precheck_stack, grouped_supported=lambda stk, e: True)
    ek.get_expert_stack = lambda owner, g, u, d, purpose: XE.get_stack(ek, "cpu", g, u, d, purpose)
    ek.grouped_situ = lambda *a, **k: XE.grouped_situ(ek, *a, **k)
    layers = []
    for n, ks in enumerate(((2.0, 2.0, 2.0, 3.0), (3.0, 3.0, 3.0, 2.0))):
        projs = _experts((512,) * 4, ks, seed=n)
        for t in (t for p in projs for t in p.ts):
            t.name = f"layer{n}.{t.name}"
        layers.append(projs)
    x, ids, w = torch.zeros(16, H, dtype=torch.float16), torch.arange(32).reshape(16, 2) % 4, torch.ones(16, 2)
    for projs in (*layers, layers[0]):
        assert XE.grouped_dispatch(ek, None, x, ids, w, *projs) is not None, st.get("moe_pf_err")
    stacks = [XE.get_stack(ek, "cpu", *projs, "prefill") for projs in layers]
    assert [s.n for s in stacks] == [4, 4] and [len(s.groups) for s in stacks] == [3, 3]
    for a, stk, gid, gsz in zip(calls, (*stacks, stacks[0]), ([0, 0, 1, 2], [2, 2, 1, 0], [0, 0, 1, 2]), ([2, 1, 1], [1, 1, 2], [2, 1, 1])):
        assert a[15] is stk.gid32 and a[15].tolist() == gid and a[15].dtype == torch.int32 and a[19] == gsz
    assert calls[0][-6] is calls[1][-6] and calls[0][-5] is calls[1][-5]             # the scratch is still shared
