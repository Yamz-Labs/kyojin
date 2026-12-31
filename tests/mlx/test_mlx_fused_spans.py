"""engine/fused_seams spans on Metal against the per-node run (the oracle): conv + clip + position temperature, two mixes in one launch, mix / loop gate + norm.
Each case also states whether the fused kernel must run, so a silent per-node fallback cannot pass."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backend import get_backend  # noqa: E402
import kyojin_core.backends.mlx  # noqa: E402,F401
from kyojin_core.engine import fused_seams as S  # noqa: E402
from kyojin_core.graph.exec import run_node  # noqa: E402

B = get_backend("mlx")
T, D = 12, 64


@pytest.fixture(autouse=True)
def _gpu_fp32(monkeypatch):
    monkeypatch.setitem(B.__dict__, "_stream", mx.float32)
    mx.set_default_device(mx.gpu)


def node(block, ins, outs, weights=None, state=None, **params):
    return types.SimpleNamespace(id=outs[0], block=block, ins=tuple(ins), outs=tuple(outs), weights=weights or {}, state=state, params=params)


def arrays(seed, **shapes):
    rng = np.random.default_rng(seed)
    return {k: mx.array(rng.normal(size=s).astype(np.float32)) for k, s in shapes.items()}


def compare(fn, nodes, outs, vals, w, monkeypatch, kernel, launches, states=("s",), owner=None):
    calls = []
    owner = owner or B.OPS
    real = getattr(owner, kernel)
    span = types.SimpleNamespace(nodes=nodes, outs=tuple(outs))
    ref, st = dict(vals), {s: {} for s in states}
    for n in nodes:
        run_node(B, n, ref, w.get, st, strict_weights=False, set_cur=False)
    monkeypatch.setattr(owner, kernel, lambda *a, **k: calls.append(1) or real(*a, **k), raising=False)
    got = fn(B, span, dict(vals), w.get, {s: {} for s in states})
    assert got is not None and set(got) == set(outs) and len(calls) == launches
    for o in outs:
        a, b = np.array(got[o].astype(mx.float32)), np.array(ref[o].astype(mx.float32))
        assert np.isfinite(b).all(), o                     # assert_allclose takes nan == nan
        np.testing.assert_allclose(a.reshape(b.shape), b, atol=1e-2, rtol=1e-2, err_msg=o)
    return got


def mix_nodes(rows=None):
    return node("depth_mix", ["a", "b"], ["y0", "y1"], {"query": "q"}, n_query=2, eps=1e-6, **({"rows": rows} if rows else {}))


@pytest.mark.parametrize("rows", [None, (1, 3)])
def test_two_mixes_run_as_one_launch(rows, monkeypatch):
    w = arrays(1, q=(3 if rows else 2, D), p=(1, D))
    nodes = [mix_nodes(rows), node("depth_mix", ["a", "b"], ["z0"], {"query": "p"}, n_query=1, eps=1e-6)]
    compare(S.depth_mix_pair, nodes, ["y0", "y1", "z0"], arrays(2, a=(T, D), b=(T, D)), w, monkeypatch, "depth_mix_rows", 1)


def test_mix_folds_its_norms(monkeypatch):
    w = arrays(3, q=(2, D), n0=(D,), n1=(D,))
    nodes = [mix_nodes()] + [node("rmsnorm", ["y%d" % k], ["z%d" % k], {"weight": "n%d" % k}, eps=1e-6) for k in range(2)]
    compare(S.mix_ctl_norm, nodes, ["z0", "z1"], arrays(4, a=(T, D), b=(T, D)), w, monkeypatch, "depth_mix_rows", 1)


@pytest.mark.parametrize("exported,launches", [(False, 1), (True, 0)])
def test_loop_gate_folds_a_private_norm_only(exported, launches, monkeypatch):
    w = arrays(5, q=(2, D), n0=(D,), down=(16, 2 * D), gain=(D, 16), forget=(D, 16))
    w.update({k: w[k] * 0.05 for k in ("down", "gain", "forget")})             # Metal tanh is nan far outside the range a gate sees
    nodes = [mix_nodes(), node("loop_control", ["y0", "y1"], ["c"], {"down": "down", "gain": "gain", "forget": "forget"}, eps=1e-6),
             node("rmsnorm", ["c"], ["z"], {"weight": "n0"}, eps=1e-6)]
    compare(S.mix_ctl_norm, nodes, ["c", "z"] if exported else ["z"], arrays(6, a=(T, D), b=(T, D)), w, monkeypatch, "loop_gate_rmsnorm_metal", launches,
            owner=B.km("hybrid_ops_metal"))


def test_conv_clip_and_position_temperature(monkeypatch):
    w = arrays(7, tk=(D, 4), sc=(32,))
    vals = {**arrays(8, x=(T, D), q=(T, D)), "pos": mx.arange(T)}
    nodes = [node("short_conv", ["x"], ["k"], {"taps": "tk"}, "s", k=4, off=0, channels=D, heads=2, dynamic=False),
             node("head_norm_clip", ["k"], ["kc"], heads=2, dim=32, mode="l2clip", clip=1.0),
             node("head_norm_clip", ["q"], ["qc"], {"scale": "sc"}, heads=2, dim=32, mode="scale_l2clip", clip=1.0),
             node("pos_scale", ["qc", "pos"], ["qp"], alpha=0.1, floor=4.0)]
    compare(S.kv_conv_clip, nodes, ["kc", "qp"], vals, w, monkeypatch, "short_conv", 1, owner=B.km("gpu_port_glue"))


@pytest.mark.parametrize("dt,rows,exported,launches", [("float16", 1, False, 1), ("bfloat16", 3, False, 1), ("float16", 1, True, 0), ("float32", 1, False, 0)])
def test_a_layer_output_norm_joins_the_add_and_the_next_norm_with_the_same_bits(dt, rows, exported, launches, monkeypatch):
    st, C = getattr(mx, dt), 6656
    monkeypatch.setitem(B.__dict__, "_stream", st)
    w = {k: (v * 0.1).astype(st) for k, v in arrays(11, v=(C,), w=(C,)).items()}
    vals = {k: v.astype(st) for k, v in arrays(12, r=(rows, C), y=(rows, C)).items()}
    nodes = [node("rmsnorm", ["y"], ["u"], {"weight": "v"}, eps=1e-8, weight_offset=1.0), node("add", ["r", "u"], ["h"]),
             node("rmsnorm", ["h"], ["z"], {"weight": "w"}, eps=1e-5, weight_offset=1.0)]
    ref, calls, real = dict(vals), [], B.OPS.norm_add_rms
    for n in nodes:
        run_node(B, n, ref, w.get, {}, strict_weights=False, set_cur=False)
    monkeypatch.setattr(B.OPS, "norm_add_rms", lambda *a: calls.append(1) or real(*a), raising=False)
    outs = ("u", "h", "z") if exported else ("h", "z")
    got = S.norm_add_rmsnorm(B, types.SimpleNamespace(nodes=nodes, outs=outs), dict(vals), w.get, {})
    assert len(calls) == launches
    if dt == "float32":
        assert got is None                    # the caller runs the nodes one by one
        return
    assert set(got) == set(outs) and all(mx.array_equal(got[k], ref[k]) for k in outs)


def test_a_window_takes_the_one_row_kernel_over_its_own_keys(monkeypatch):
    from kyojin_core.backends.mlx_gqa_gdn import _GqaKern
    from kyojin_core.graph import gqa_block as Q
    kern, seen, real = _GqaKern(2, 128), [], _GqaKern.row_kernel
    q, K, V = (v.astype(mx.float16) for v in arrays(13, q=(1, 32, 1, 128), K=(1, 2, 1536, 128), V=(1, 2, 1536, 128)).values())
    monkeypatch.setattr(_GqaKern, "row_kernel", lambda *a, **k: seen.append(k["window"]) or real(*a, **k))
    pos, keys = mx.array([1100], dtype=mx.int32), mx.arange(1536)
    for w in (2048, 1101, 1024, 100, 1):
        ref = mx.fast.scaled_dot_product_attention(q, K, V, scale=kern.scale, mask=((keys <= 1100) & (keys > 1100 - w))[None])
        assert mx.abs(Q.attend_rows(B.OPS, kern, q, K, V, pos, w) - ref).max() < 2e-3, w
    assert seen == [0, 1101, 1024, 100, 1]


@pytest.mark.parametrize("mode", ["neox", "norm"])
def test_the_rope_of_one_row_is_its_row_of_a_block(mode):
    x = arrays(14, x=(4, 6, 64))["x"].astype(mx.float16)
    whole = B.rope_launch(x, mx.arange(9, 13), dims=64, base=1e4, mode=mode)
    one = B.rope_launch(x[2:3], mx.array([11]), dims=64, base=1e4, mode=mode)
    assert one.shape == (1, 6, 64) and mx.array_equal(one, whole[2:3])


@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
@pytest.mark.parametrize("base,scale,weighted", [(1e4, 1.0, True), (5e5, 1.7, False), (0.0, 0.83, False), (0.0, 1.0, True)])
@pytest.mark.parametrize("hd", [64, 128])
def test_q_and_k_heads_of_one_row_have_the_bits_of_norm_scale_and_rope(dt, base, scale, weighted, hd):
    st, qk = getattr(mx, dt), B.km("qk_rows")
    for seed, at in ((1, 0), (2, 1023), (3, 130001)):
        v = {k: (x * m).astype(st) for (k, x), m in zip(arrays(seed, q=(1, 6 * hd), k=(1, 2 * hd), wq=(hd,), wk=(hd,)).items(), (9.0, 0.02, 1.0, 1.0))}
        ws = [v["wq"], v["wk"]] if weighted else []
        pos = mx.array([at], dtype=mx.int32)
        assert qk.takes(v["q"], v["k"], hd, ws)
        got = qk.norm_rope(v["q"], v["k"], pos, head_dim=hd, eps=1e-5, scale=scale, weights=ws, base=base)
        for name, y, c, w in (("q", got[0], scale, "wq"), ("k", got[1], 1.0, "wk")):
            ref = B.rmsnorm(v[name], eps=1e-5, scale=c, **({"weight": v[w]} if weighted else {"head_dim": hd}))
            ref = B.rope_heads(ref, pos, dims=hd, base=base, head_dim=hd) if base else ref
            assert ref.dtype == y.dtype == st and mx.array_equal(y, ref), (name, at, int((y != ref).sum()))


@pytest.mark.parametrize("gate", ["linear", "given", "none"])
@pytest.mark.parametrize("base", [1e4, 0.0])
def test_one_row_of_attention_runs_its_norms_and_gate_inside_with_the_same_bits(gate, base, monkeypatch):
    from kyojin_core.backends.mlx_mla import FixedMlaKV
    st, hd, H, HK, cap = mx.float16, 128, 8, 2, 1536
    monkeypatch.setitem(B.__dict__, "_stream", st)
    pos = mx.array([1100], dtype=mx.int32)
    vals = {k: v.astype(st) for k, v in arrays(21, q=(1, H * hd), k=(1, HK * hd), v=(1, HK * hd), x=(1, 256), g=(1, H * hd)).items()} | {"pos": pos}
    kv = {k: v.astype(st) for k, v in arrays(22, k=(1, HK, cap, hd), v=(1, HK, cap, hd)).items()}
    w = {"gw": arrays(23, w=(H * hd, 256))["w"].astype(st)}
    rope = dict(dims=hd, base=base, head_dim=hd, mode="neox")
    nodes = [node("rmsnorm", ["q"], ["qn"], eps=1e-5, scale=1.3, head_dim=hd), node("rmsnorm", ["k"], ["kn"], eps=1e-5, head_dim=hd)]
    nodes += [node("rope_heads", ["qn", "pos"], ["qr"], **rope), node("rope_heads", ["kn", "pos"], ["kr"], **rope)] if base else []
    nodes += [node("attn_gqa", ["qr", "kr", "v", "pos"] if base else ["qn", "kn", "v", "pos"], ["a"], state="s", n_head=H, n_kv=HK, head_dim=hd, window=0)]
    nodes += [node("linear", ["x"], ["g2"], {"weight": "gw"})] if gate == "linear" else []
    nodes += [node("sigmoid_gate", ["a", "g2" if gate == "linear" else "g"], ["y"])] if gate != "none" else []
    out = nodes[-1].outs[0]

    def store():
        s = FixedMlaKV(cap)
        s["k"], s["v"] = kv["k"] + 0, kv["v"] + 0
        return {"s": s}
    ref = dict(vals)
    s0, s1 = store(), store()
    for n in nodes:
        run_node(B, n, ref, w.get, s0, strict_weights=False, set_cur=False)
    lone = []
    monkeypatch.setattr(B, "sigmoid_gate", lambda *a, **k: lone.append(1), raising=False)
    got = S.gqa_row(B, types.SimpleNamespace(nodes=nodes, outs=(out,)), dict(vals), w.get, s1)
    assert not lone and set(got) == {out} and mx.array_equal(got[out], ref[out])
    assert all(mx.array_equal(s0["s"][n], s1["s"][n]) for n in ("k", "v"))
    rows = {k: mx.concatenate([v, v * 0.5, v + 0.25]) for k, v in vals.items() if k != "pos"} | {"pos": mx.arange(1100, 1103, dtype=mx.int32)}      # a verify pass
    monkeypatch.undo()
    monkeypatch.setitem(B.__dict__, "_stream", st)
    ref, s0, s1 = dict(rows), store(), store()
    for n in nodes:
        run_node(B, n, ref, w.get, s0, strict_weights=False, set_cur=False)
    got = S.gqa_row(B, types.SimpleNamespace(nodes=nodes, outs=(out,)), dict(rows), w.get, s1)
    assert set(got) == {out} and mx.array_equal(got[out], ref[out]) and all(mx.array_equal(s0["s"][n], s1["s"][n]) for n in ("k", "v"))


@pytest.mark.parametrize("dt", ["float16", "bfloat16"])
@pytest.mark.parametrize("base", [1e4, 0.0])
def test_q_and_k_heads_of_many_rows_are_those_of_each_row(dt, base):
    """rows of three sessions, each at its own positions: the bits of the one-row launch"""
    st, qk, hd = getattr(mx, dt), B.km("qk_rows"), 128
    v = {k: x.astype(st) for k, x in arrays(5, q=(12, 6 * hd), k=(12, 2 * hd), wq=(hd,), wk=(hd,)).items()}
    pos, kw = mx.array([p + j for p in (0, 977, 130001) for j in range(4)], dtype=mx.int32), dict(head_dim=hd, eps=1e-5, scale=1.7, weights=[v["wq"], v["wk"]], base=base)
    assert qk.takes(v["q"], v["k"], hd, kw["weights"])
    got = qk.norm_rope(v["q"], v["k"], pos, **kw)
    for r in range(12):
        one = qk.norm_rope(v["q"][r:r + 1], v["k"][r:r + 1], pos[r:r + 1], **kw)
        assert all(mx.array_equal(a[r:r + 1], b) for a, b in zip(got, one)), r


@pytest.mark.parametrize("which", ["q", "k", "pos", "weights"])
def test_head_rows_of_a_strided_view_are_the_rows_of_its_copy(which):
    """positions of every other row, a weight cut out of a table: a view gives the bits of its copy"""
    from kyojin_core.ext.mlx import qk_rows as qk
    mx.random.seed(3)
    R, hd = 6, 128
    v = {"q": mx.random.normal((R, 8 * hd)).astype(mx.float16), "k": mx.random.normal((R, 2 * hd)).astype(mx.float16),
         "pos": mx.array([5, 900, 17, 18000, 3, 44], dtype=mx.int32), "weights": mx.random.uniform(0.5, 1.5, (hd,)).astype(mx.float16)}

    def run(a):
        return qk.norm_rope(a["q"], a["k"], a["pos"], head_dim=hd, eps=1e-5, scale=1.5, weights=(a["weights"], a["weights"]), base=1e6)
    wide = mx.stack([v[which], v[which] + 1], axis=1).reshape(-1, *v[which].shape[1:])
    mx.eval(wide, *v.values())
    want, got = run(v), run({**v, which: wide[::2]})
    assert all(mx.array_equal(a, b).item() for a, b in zip(want, got))
