"""engine/fused_seams.moe_tail / moe_block: routed combine + sigmoid-gated shared expert + residual add + RMSNorm in one launch (V1 kyojin_add_rms_moe), and the
router + shared gate in V1's two launches (moe_router_select.route_gate), equal the node-by-node composition; both decline (None) off pattern."""
import types

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.engine import fused_seams as S  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402

gpu = pytest.mark.skipif(not mx.metal.is_available(), reason="the seams run on the Metal stream only")

T, K, H, E = 2, 4, 256, 32


def _node(block, ins, outs, params=None, weights=None):
    return types.SimpleNamespace(block=block, ins=list(ins), outs=list(outs), params=dict(params or {}), weights=dict(weights or {}))


def _setup(seed=0, stream=None):
    r = np.random.default_rng(seed)
    f16 = lambda *s, sc=1.0: mx.array((r.standard_normal(s) * sc).astype(np.float16))
    x2, resid = f16(T, H), f16(T, H)
    Y = f16(E, H, sc=0.5)                                          # expert e's output row (stand-in for the gathered GEMVs): y[t, k] = Y[sel[t, k]]
    shv = f16(T, H, sc=0.5)                                        # shared expert output
    gw = mx.array((r.standard_normal((1, H)) * 0.05).astype(np.float32))      # shared gate row (GGUF keeps it f32)
    rw = mx.array((r.standard_normal((E, H)) * 0.2).astype(np.float32))       # f32 router
    nw = f16(H, sc=0.1)
    sel = mx.array(r.integers(0, E, (T, K)).astype(np.int32))
    wts = mx.array(r.random((T, K)).astype(np.float32))
    sw = lambda x, s: Y[s.astype(mx.int32)]
    down = types.SimpleNamespace(switch=lambda g, u, clamp=0.0: sw)
    W = {"e.down": down, "e.gate": object(), "e.up": object(), "sh.gate": "g", "sh.up": "u", "sh.down": "d", "g.w": gw, "n.w": nw, "r.w": rw}

    def moe_route(x, *, top_k, score, norm, scale, router):
        be.routed += 1
        p = mx.softmax(x.astype(mx.float32) @ router.T, axis=-1)
        i = mx.argsort(-p, axis=-1)[:, :top_k]
        w = mx.take_along_axis(p, i, axis=-1)
        return i, w / w.sum(-1, keepdims=True)
    be = types.SimpleNamespace(stream=stream or mx.float16, routed=0, moe_route=moe_route, OPS=get_ops("mlx"),
                               dense_mlp=lambda x, act, gate, up, down: shv,
                               linear=lambda x, weight: x.astype(weight.dtype) @ weight.T,
                               _norm_weight=lambda x, w, off: (w.astype(mx.float32) + off).astype(x.dtype))
    route = _node("moe_route", ["x2"], ["sel", "wts"], {"top_k": K, "score": "softmax", "norm": True, "scale": 1.0}, {"router": "r.w"})
    nodes = [_node("moe_experts", ["x2", "sel", "wts"], ["re"], {"act": "swiglu"}, {"down": "e.down", "gate": "e.gate", "up": "e.up"}),
             _node("dense_mlp", ["x2"], ["sh"], {"act": "swiglu"}, {"gate": "sh.gate", "up": "sh.up", "down": "sh.down"}),
             _node("linear", ["x2"], ["shg"], {}, {"weight": "g.w"}),
             _node("sigmoid_gate", ["sh", "shg"], ["shs"]),
             _node("add", ["re", "shs"], ["f"]),
             _node("add", ["r1", "f"], ["out"]),
             _node("rmsnorm", ["out"], ["xn"], {"eps": 1e-6, "weight_offset": 1.0}, {"weight": "n.w"})]
    tail = types.SimpleNamespace(nodes=nodes, outs=["out", "xn"])
    block = types.SimpleNamespace(nodes=[route] + nodes, outs=["out", "xn"])
    vals = {"x2": x2, "sel": sel, "wts": wts, "r1": resid}
    ref = dict(x2=x2, resid=resid, Y=Y, shv=shv, gw=gw, nw=nw, rw=rw, sel=sel, wts=wts)
    return be, tail, block, vals, W.get, ref


def _reference(ref, routed=False, eps=1e-6, off=1.0):
    f32 = mx.float32
    sel, wts = ref["sel"], ref["wts"]
    if routed:                                                     # numpy softmax top-k, renormalised (lowest index on ties)
        p = np.array(mx.softmax(ref["x2"].astype(f32) @ ref["rw"].T, axis=-1))
        si = np.argsort(-p, axis=-1, kind="stable")[:, :K]
        sp = np.take_along_axis(p, si, -1)
        sel, wts = mx.array(si.astype(np.int32)), mx.array((sp / sp.sum(-1, keepdims=True)).astype(np.float32))
    y = ref["Y"][sel].astype(f32)
    comb = (y * wts[..., None]).sum(1) + mx.sigmoid(ref["x2"].astype(f32) @ ref["gw"].T) * ref["shv"].astype(f32)
    h = (ref["resid"].astype(f32) + comb).astype(mx.float16)
    w = (ref["nw"].astype(f32) + off).astype(mx.float16)
    return h, mx.fast.rms_norm(h, w, eps)


def _close(out, ref):
    h_ref, n_ref = ref
    h, n = np.array(out["out"].astype(mx.float32)), np.array(out["xn"].astype(mx.float32))
    return (np.allclose(h, np.array(h_ref.astype(mx.float32)), atol=2e-2, rtol=1e-2)
            and np.allclose(n, np.array(n_ref.astype(mx.float32)), atol=3e-2, rtol=2e-2))


@gpu
def test_moe_tail_matches_node_by_node():
    with mx.stream(mx.gpu):
        be, tail, _, vals, weight, ref = _setup()
        out = S.moe_tail(be, tail, vals, weight, None)
        assert out is not None and set(out) == {"out", "xn"}
        assert _close(out, _reference(ref))


@gpu
def test_moe_block_v1_router_matches_node_by_node():
    with mx.stream(mx.gpu):
        be, _, block, vals, weight, ref = _setup(seed=1)
        out = S.moe_block(be, block, vals, weight, None)
        assert out is not None and be.routed == 0                       # router + shared gate went through the V1 launches
        assert _close(out, _reference(ref, routed=True))


@gpu
def test_moe_block_declines_unmatched_router():
    with mx.stream(mx.gpu):
        be, _, block, vals, weight, _ = _setup(seed=3)
        block.nodes[0].params["score"] = "sigmoid"                      # not the softmax router: the route node runs
        out = S.moe_block(be, block, vals, weight, None)
        assert out is not None and be.routed == 1


@gpu
def test_moe_tail_declines_off_pattern(monkeypatch):
    with mx.stream(mx.gpu):
        be, tail, _, vals, weight, _ = _setup(stream=mx.float32)
        assert S.moe_tail(be, tail, vals, weight, None) is None          # fp32 stream: never touched
        be, tail, _, vals, weight, _ = _setup()
        tail.nodes[3].ins = ["sh", "other"]                                # sigmoid gate not fed by the shared gate linear
        assert S.moe_tail(be, tail, vals, weight, None) is None
        be, tail, _, vals, weight, _ = _setup()
        tail.nodes[0].params["act"] = "geglu"
        assert S.moe_tail(be, tail, vals, weight, None) is None


def _nodes_apart(ref, y, st):
    """the slot sum, the product, the sigmoid gate and the add as the blocks run them"""
    from kyojin_core.graph.moe_block import combine
    from kyojin_core.graph import block_math as BM
    o = get_ops("mlx")
    gl = (ref["x2"][:1].astype(ref["gw"].dtype) @ ref["gw"].T).astype(st)
    return combine(o, y, ref["wts"][:1], st) + BM.sigmoid_gate(o, ref["shv"][:1], gl)


@gpu
@pytest.mark.parametrize("seed", range(6))
def test_shared_expert_sum_is_the_nodes_to_the_bit(seed):
    with mx.stream(mx.gpu):
        be, tail, _, vals, weight, ref = _setup(seed=seed)
        span = types.SimpleNamespace(nodes=tail.nodes[:5], outs=["f"])
        be.dense_mlp = lambda x, act, gate, up, down: ref["shv"][:x.shape[0]]
        both = S.moe_shared_sum(be, span, vals, weight, None)["f"]
        one = {k: v[:1] for k, v in vals.items()}
        out = S.moe_shared_sum(be, span, one, weight, None)
        assert set(out) == {"f"} and mx.array_equal(out["f"], _nodes_apart(ref, ref["Y"][ref["sel"][:1]], mx.float16)).item()
        assert both.shape[0] == vals[next(iter(vals))].shape[0] and mx.array_equal(both[:1], out["f"]).item()      # a row of a pass is the row alone
        tail.nodes[3].params["round_sigmoid"] = True                                       # another rounding of the gate
        assert S.moe_shared_sum(be, span, one, weight, None) is None


@gpu
@pytest.mark.parametrize("st,gd", [(mx.float16, mx.float32), (mx.float16, mx.float16), (mx.bfloat16, mx.bfloat16), (mx.bfloat16, mx.float32)])
@pytest.mark.parametrize("H,K", [(1152, 4), (2048, 8), (3072, 6), (6144, 1), (16384, 4)])
def test_gated_slot_sum_keeps_the_bits_on_every_width(st, gd, H, K):
    from kyojin_core.backends.mlx_moe_experts import gated_sum_k
    with mx.stream(mx.gpu):
        for i, sc in enumerate((0.05, 1.0, 8.0, 0.0)):
            r = np.random.default_rng(H + i)
            n = lambda *s: mx.array(r.standard_normal(s).astype(np.float32))
            y, ref = n(1, K, H).astype(st), dict(x2=(n(1, H) * sc).astype(st), gw=(n(1, H) * 0.05).astype(gd), shv=n(1, H).astype(st), wts=mx.array(r.random((1, K)).astype(np.float32)))
            assert mx.array_equal(gated_sum_k(y, ref["wts"], ref["shv"], ref["x2"], ref["gw"]), _nodes_apart(ref, y, st)).item()
        assert gated_sum_k(y, ref["wts"], ref["shv"].astype(mx.float32), ref["x2"], ref["gw"]) is None


@gpu
@pytest.mark.parametrize("st", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("T", [2, 5, 8])
def test_gated_slot_sum_of_rows_is_each_row_alone(st, T):
    from kyojin_core.backends.mlx_moe_experts import gated_sum_k
    with mx.stream(mx.gpu):
        r, H, K = np.random.default_rng(T), 2048, 8
        n = lambda *s: mx.array(r.standard_normal(s).astype(np.float32)).astype(st)
        y, w, sh, x, g = n(T, K, H), mx.array(r.random((T, K)).astype(np.float32)), n(T, H), n(T, H), n(1, H).astype(mx.float32) * 0.05
        got = gated_sum_k(y, w, sh, x, g)
        assert got.shape == (T, H) and mx.array_equal(got, mx.concatenate([gated_sum_k(y[i:i + 1], w[i:i + 1], sh[i:i + 1], x[i:i + 1], g) for i in range(T)])).item()


def test_patterns_longest_first():
    names = [p[0] for p in S.fused_patterns()]
    assert names.index("moe_block_v1") < names.index("moe_tail_v1") < names.index("moe_shared_sum") < names.index("add_rmsnorm_v1")
