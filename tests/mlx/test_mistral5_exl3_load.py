"""EXL3 (mul1) loading of mistral_large5 on MLX, CPU only, no kernel (a stub factory stands in for Exl3Linear): a synthetic pack in the real
tensor layout of NemoChonk-Flash-422B-EXL3 (`<p>.{trellis,suh,svh,mul1}` per linear; per-expert `layers.L.experts.E.{w1,w2}`; q|k|v stored apart
and fused by the table concat; shared experts; dense FFN; `output` lm_head; bf16 norms) must bind every name the builder reads, by format only:
dense / shared / lm_head -> Exl3MlxLinear, q|k|v -> Exl3MlxConcat (rows in order), routed experts -> Exl3MlxExperts (non-gated up -> relu2_clamp -> down).
Also: params.json beside config.json is the architecture the builder reads."""
import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_exl3 import Exl3MlxConcat, Exl3MlxExperts, Exl3MlxLinear  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from tests.weights.synth import write_st  # noqa: E402

H, F, E, K = 32, 16, 4, 2            # model dim, expert dim, experts, trellis words per 16x16 tile (bits)
C = 16.0


@pytest.fixture(autouse=True)
def _cpu():
    mx.set_default_device(mx.cpu)


def _lin(t, name, kin, nout, tag, rs):
    tr = np.zeros((kin // 16, nout // 16, 16 * K), np.int16)
    tr[0, 0, 0] = tag
    t[f"{name}.trellis"] = ("I16", tr.shape, tr.tobytes())
    t[f"{name}.suh"] = ("F16", (kin,), rs.uniform(-1, 1, kin).astype(np.float16).tobytes())
    t[f"{name}.svh"] = ("F16", (nout,), rs.uniform(-1, 1, nout).astype(np.float16).tobytes())
    t[f"{name}.mul1"] = ("I32", (), np.array(0, np.int32).tobytes())


def _bf16(t, name, shape, rs):
    t[name] = ("BF16", shape, (rs.normal(0, 1, shape).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes())


NQ, NKV = 32, 16                    # q / k / v output rows (v = k)


def _pack(tmp_path):
    rs, t = np.random.RandomState(0), {}
    for p, n in (("wq", NQ), ("wk", NKV), ("wv", NKV)):
        _lin(t, f"layers.0.attention.{p}", H, n, {"wq": 1, "wk": 2, "wv": 3}[p], rs)
    for p in ("q", "k", "v"):
        _bf16(t, f"layers.0.attention.{p}_conv1d.weight", (4 * 8, 1, 4), rs)
    _lin(t, "layers.0.attention.wo", NQ, H, 4, rs)
    _lin(t, "layers.2.ffn.ffn.w1", H, F, 5, rs)                              # dense FFN (its own sublayer index)
    _lin(t, "layers.2.ffn.ffn.w2", F, H, 6, rs)
    _lin(t, "layers.1.shared_experts.w1", H, F, 7, rs)
    _lin(t, "layers.1.shared_experts.w2", F, H, 8, rs)
    _lin(t, "layers.1.routed_expert_down_proj", H, F, 9, rs)                  # latent in / out
    _lin(t, "layers.1.routed_expert_up_proj", F, H, 10, rs)
    for e in range(E):
        _lin(t, f"layers.1.experts.{e}.w1", F, F, 20 + e, rs)                 # up   [N, K] = [F, F] in the latent space
        _lin(t, f"layers.1.experts.{e}.w2", F, F, 30 + e, rs)                 # down
    _lin(t, "output", H, 64, 11, rs)
    _bf16(t, "norm.weight", (H,), rs)
    _bf16(t, "tok_embeddings.weight", (64, H), rs)
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_large5", "quantization_config": {"quant_method": "exl3", "codebook": "mul1"}}))
    return str(tmp_path)


def _factory(t, u, v, cb):
    """stub of Exl3Linear: y[r, j] = tag / 8 * sum(x[r]) + svh[j]; the tag is the first trellis word (identifies the tensor)"""
    tag, svh = float(np.array(t).reshape(-1)[0]), np.array(v, np.float32)
    assert cb == "mul1"

    def call(x, fq8=False):
        return (x.astype(mx.float32).sum(-1, keepdims=True) * (tag / 8) + mx.array(svh)[None]).astype(mx.float16)
    return call


@pytest.fixture
def W(tmp_path):
    return MlxPackWeights(_pack(tmp_path), family="mistral_large5", exl3_factory=_factory)


def _ref(tag, svh, x):
    return x.astype(np.float32).sum(-1, keepdims=True) * (tag / 8) + svh[None]


def test_dense_shared_latent_and_head_bind_as_exl3_linears(W):
    for n, tag in (("layers.2.ffn.ffn.w1.weight", 5), ("layers.2.ffn.ffn.w2.weight", 6), ("layers.1.shared_experts.w1.weight", 7),
                   ("layers.1.shared_experts.w2.weight", 8), ("layers.1.routed_expert_down_proj.weight", 9), ("layers.1.routed_expert_up_proj.weight", 10),
                   ("layers.0.attention.wo.weight", 4), ("output.weight", 11)):
        assert n in W, n
        w = W(n)
        assert isinstance(w, Exl3MlxLinear) and w.fmt == "exl3" and w.cb == "mul1", (n, type(w))
        x = np.random.RandomState(tag).normal(0, 1, (3, w.kin)).astype(np.float16)
        y0 = np.array(w(mx.zeros((1, w.kin), mx.float16))).astype(np.float32)             # = svh of this very tensor
        y = np.array(w(mx.array(x))).astype(np.float32)
        assert y.shape == (3, w.nout) and np.allclose(y - y0, x.astype(np.float32).sum(-1, keepdims=True) * tag / 8, rtol=2e-2, atol=2e-2), n
    assert isinstance(W("norm.weight"), mx.array)


def test_qkv_concat_keeps_part_order_and_rows(W):
    q = W("layers.0.gdn.qkv.weight")
    assert isinstance(q, Exl3MlxConcat) and q.fmt == "exl3" and (q.nout, q.kin) == (NQ + 2 * NKV, H)
    x = mx.array(np.random.RandomState(1).normal(0, 1, (3, H)).astype(np.float16))
    y = np.array(q(x)).astype(np.float32)
    parts = [np.array(p(x)).astype(np.float32) for p in q.parts]
    assert [p.shape[-1] for p in parts] == [NQ, NKV, NKV] and np.array_equal(y, np.concatenate(parts, -1))
    s = np.array(x).astype(np.float32).sum(-1)
    for tag, p in zip((1, 2, 3), parts):                             # q | k | v = tags 1 | 2 | 3 (the stub scales by the tag)
        assert np.allclose(p - p.mean(0, keepdims=True), (s * tag / 8)[:, None] - (s * tag / 8).mean(), atol=0.05)
    assert W("layers.0.gdn.conv.weight").shape[0] == 3 * 4 * 8       # the dense conv taps still concatenate


def test_routed_experts_up_down_stacks_and_relu2_clamp(W):
    up, down = W("layers.1.experts.up.weight"), W("layers.1.experts.down.weight")
    assert up is down and isinstance(up, Exl3MlxExperts) and not up.gated and up.n_expert == E and up.exl3_moe
    assert W.bound["layers.1.experts"] == f"exl3-ud-moe-{E}"
    st_u, st_d = up.stacks["up"], up.stacks["down"]
    assert (st_u.experts, st_u.kin, st_u.nout, st_u.cb) == (E, F, F, "mul1") and st_d.experts == E
    for e in range(E):                                               # each slice of the ragged stack is the expert's own tensor, w1 = up / w2 = down
        assert int(np.array(st_u.expert_trellis(e)).reshape(-1)[0]) == 20 + e
        assert int(np.array(st_d.expert_trellis(e)).reshape(-1)[0]) == 30 + e
    rs = np.random.RandomState(5)
    T, k = 3, 2
    x = rs.normal(0, 1, (T, F)).astype(np.float16)
    sel = np.array([[0, 2], [1, 2], [3, 0]], np.int32)
    w = rs.uniform(0.2, 1, (T, k)).astype(np.float32)
    y = np.array(up(mx.array(x), mx.array(sel), mx.array(w), act=f"relu2_clamp@{C:g}")).astype(np.float32)
    svh = lambda st, e: np.array(st.svh[e], np.float32)               # noqa: E731
    ref = np.zeros((T, F), np.float32)
    for r in range(T):
        for j in range(k):
            e = int(sel[r, j])
            h = _ref(20 + e, svh(st_u, e), x[r:r + 1]).astype(np.float16).astype(np.float32)
            h = np.maximum(C * np.tanh(h / C), 0) ** 2
            ref[r] += w[r, j] * _ref(30 + e, svh(st_d, e), h.astype(np.float16))[0]
    assert np.allclose(y, ref, rtol=2e-2, atol=2e-2), np.abs(y - ref).max()
    with pytest.raises(NotImplementedError):
        up(mx.array(x), mx.array(sel), mx.array(w), act="swiglu")


def test_lru_bounds_the_per_expert_linears(W, monkeypatch):
    monkeypatch.setattr(Exl3MlxExperts, "LRU", 2)
    ex = Exl3MlxExperts(stacks=W("layers.1.experts.up.weight").stacks, n_expert=E, factory=_factory)
    for e in range(E):
        ex.lin("up", e)
    assert list(ex._lin["up"]) == [2, 3]


def test_params_json_beside_config_json_is_the_architecture(tmp_path):
    from kyojin_core.add import source
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mistral_large5", "hidden_size": 32}))
    (tmp_path / "params.json").write_text(json.dumps({"dim": 32, "hybrid_layer_pattern": "M-", "gdp": {"n_qk_heads": 1}}))
    c = source.read_config(str(tmp_path), "safetensors")
    assert c["model_type"] == "mistral_large5" and c["raw"]["dim"] == 32 and "gdp" in c["raw"]
    (tmp_path / "params.json").write_text(json.dumps({"dim": 32}))                    # not a Mistral 5 hybrid: config.json as before
    assert "hidden_size" in source.read_config(str(tmp_path), "safetensors")["raw"]


def test_nongated_moegather_nproj1_source_and_wiring(W, monkeypatch):
    """MoeGather(up=None, act="relu2_clamp"): one projection through rot -> gemv -> mid -> gemv -> final (no chain / fused / grouped); sources only, no Metal run"""
    from kyojin_core.ext.mlx import metal_src as S, moe as M
    ex = W("layers.1.experts.up.weight")
    seen = {}

    def fake_kernel(key, **kw):
        src = kw["source"]() if callable(kw["source"]) else kw["source"]
        seen[kw["name"].split("_")[1]] = (kw, src)
        return lambda inputs, output_shapes, output_dtypes, **_: [mx.zeros(s, d) for s, d in zip(output_shapes, output_dtypes)]
    monkeypatch.setattr(M, "_kernel", fake_kernel)
    g = M.MoeGather(ex.stacks["up"], None, ex.stacks["down"], 2, act="relu2_clamp", limit=C, wpre=False)
    assert g.nproj == 1 and g.u is None and g.ks_gu == ex.stacks["up"].ks and not g.chain_ok(1) and not g.chain_ok(4)
    assert not (g.union or g.grouped or g.hotk)
    P = g._params(3)
    assert P["npairs"] == 6
    with pytest.raises(AssertionError):
        M.MoeGather(ex.stacks["up"], None, ex.stacks["down"], 2)                       # a single projection needs the non-gated act
    with pytest.raises(AssertionError):
        M.MoeGather(ex.stacks["up"], ex.stacks["up"], ex.stacks["down"], 2, act="relu2_clamp")
    x, ids = mx.zeros((3, F), mx.float16), mx.zeros((6,), mx.int32)
    xh = g.rot_gu(x, ids)
    assert xh.shape == (6, F)                                                          # nproj * npairs rows
    part = g.gemv_gu(xh, ids, 3)
    assert part.shape[0] == 6 and "_p1" in seen["gg"][0]["name"] and "tr1" not in seen["gg"][0]["input_names"]
    g.mid(part, ids, mx.zeros((6,), mx.float32), 3)
    mid_kw, mid_src = seen["mid"]
    assert mid_kw["input_names"][3:5] == ["svh0", "svh1"]
    assert "float4 gu[1]" in mid_src and "pj < 1" in mid_src and "p * 1 + pj" in mid_src and "NPROJ" not in mid_src
    assert "metal::precise::tanh(u4 / 16.0f)" in mid_src and "max(16.0f * t4, 0.0f)" in mid_src and "a4 = r4 * r4" in mid_src
    assert "metal::precise::exp" not in mid_src and "gu[1]" not in mid_src.replace("gu[1];", "")
    assert S.mid_source(C, False, False, act="swiglu").count("pj < 2") == 1                # the 2-projection kernels are unchanged
    assert "wts[p]" in S.mid_source(C, True, False, act="relu2_clamp")
    assert "suh1" not in S.rot_gather_source(1, True) and "suh1" in S.rot_gather_source(2, True)
