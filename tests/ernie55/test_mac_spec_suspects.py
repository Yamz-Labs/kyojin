"""CPU checks of docs/MAC_SPEC_SUSPECTS.md: does an ERNIE-5.5 MLX op (or the whole graph) give different teacher-forced logits for T=1 stepping vs verify chunks of
5 rows (Stepper.step(rows="all")) vs 64-row chunks? mx.cpu, toy shapes, no checkpoint, no torch, no GPU kernel (the GPU-only paths -- mHC Metal kernel, EXL3 / MoeGather,
NAX matmuls -- are NOT exercised here; see the doc for their GPU checks).

Verdicts (fp32 toy, CPU): every graph op is chunk-invariant to fp32 rounding (logic -- masks, positions / rope offsets, ring / pool write order, MLA fixed buffers,
compiled step cache -- is ruled out); the residual T-dependence is numeric and is amplified by the router top-k (a 1-ulp input change flips an expert)."""
import os

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
mx.set_default_device(mx.cpu)

from kyojin_core.backends.mlx_swa_pool import MlxSwaPool                       # noqa: E402
from kyojin_core.backends.mlx_mla import FixedMlaKV, mla_graph                 # noqa: E402
from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from kyojin_core.weights.hc_hybrid_hf import legacy_name                          # noqa: E402

YARN = dict(factor=16, orig=65536, beta_fast=32, beta_slow=1)


def _chunks(n, c):
    return [(a, min(a + c, n)) for a in range(0, n, c)]


def _rel(a, b):
    a, b = np.array(a.astype(mx.float32), np.float64), np.array(b.astype(mx.float32), np.float64)
    return float(np.abs(a - b).max() / (np.abs(a).max() + 1e-30))


# ---- suspect: HCA attn_swa_pool (window ring + gated pool + sink) ----------------------------------------------------------------------------------------------------------------------------

def _swa_run(chunk, N, dt, ratio=8, window=16, H=2, hd=32, D=24, rd=8, seed=0):
    rng = np.random.default_rng(seed)
    q = mx.array(rng.normal(size=(N, H * hd)).astype(np.float32)).astype(dt)
    kv = mx.array(rng.normal(size=(N, hd)).astype(np.float32)).astype(dt)
    x = mx.array(rng.normal(size=(N, D)).astype(np.float32)).astype(dt)
    w = dict(sinks=rng.normal(size=H), ckv=rng.normal(size=(hd, D)) / 4, cgate=rng.normal(size=(hd, D)) / 4, cape=rng.normal(size=(ratio, hd)), cnorm=1 + rng.normal(size=hd) / 10)
    w = {k: mx.array(np.asarray(v, np.float32)).astype(dt) for k, v in w.items()}
    be, st, outs = MlxSwaPool(), {}, []
    for a, b in _chunks(N, chunk):
        o = be.attn_swa_pool(q[a:b], kv[a:b], x[a:b], mx.arange(a, b, dtype=mx.int32), n_head=H, head_dim=hd, rope_dim=rd, window=window, ratio=ratio, eps=1e-6,
                             base=10000.0, yarn=YARN, state=st, **w)
        mx.eval(o, st)
        outs.append(o)
    return mx.concatenate(outs, 0)


@pytest.mark.parametrize("chunk", [5, 3, 8, 64])
def test_swa_pool_t1_vs_chunks_fp32(chunk):
    """masks, ring order, pool block writes across block boundaries (ratio 8, window 16, 70 tokens): same keys, same pool entries for any chunk size"""
    a, b = _swa_run(1, 70, mx.float32), _swa_run(chunk, 70, mx.float32)
    assert _rel(a, b) < 1e-5, _rel(a, b)


def test_swa_pool_t1_vs_t5_bf16_io():
    """bf16 in / out (the real dtypes): the T=5 rows round to the same bf16 values up to 1 ulp"""
    a, b = _swa_run(1, 70, mx.bfloat16), _swa_run(5, 70, mx.bfloat16)
    assert _rel(a, b) < 2e-2, _rel(a, b)


# ---- suspect: MLA (fixed buffers, rope offset = pos[0], T > 8 slices S, bf16 scores) --------------------------------------------------------------------------------------------------------

def _mla_run(chunk, N, dt, H=2, R=16, P=8, NO=8, VD=8, cap=96, seed=1):
    from kyojin_core.backends.mlx_sparse_mla import SparseMlaBlocks
    rng = np.random.default_rng(seed)
    q = mx.array(rng.normal(size=(N, H * (NO + P))).astype(np.float32)).astype(dt)
    kva = mx.array(rng.normal(size=(N, R + P)).astype(np.float32)).astype(dt)
    k_b = mx.array((rng.normal(size=(H, R, NO)) / 3).astype(np.float32)).astype(dt)
    v_b = mx.array((rng.normal(size=(H, VD, R)) / 3).astype(np.float32)).astype(dt)
    sinks = mx.array(rng.normal(size=H).astype(np.float32)).astype(dt)
    st, outs, be = FixedMlaKV(cap), [], SparseMlaBlocks()
    for a, b in _chunks(N, chunk):
        pos = mx.arange(a, b, dtype=mx.int32)
        qr = be.rope_heads(q[a:b], pos, dims=P, base=10000.0, head_dim=NO + P, mode="norm")        # the graph's qrope node (rope_heads, mode norm)
        o = mla_graph(qr, kva[a:b], pos, None, n_head=H, kv_lora=R, rope_dim=P, window=0, rope_base=10000.0, k_b=k_b, v_b=v_b, sinks=sinks, state=st, rope_q=False)
        mx.eval(o, st)
        outs.append(o)
    return mx.concatenate(outs, 0)


@pytest.mark.parametrize("chunk", [5, 8, 9, 64])
def test_mla_fixed_t1_vs_chunks_fp32(chunk):
    """rope offset pos[0] for q / k_pe, slice_update at p0, causal mask over the cap buffer (T <= 8) or the S = p0 + T slice (T > 8)"""
    a, b = _mla_run(1, 80, mx.float32), _mla_run(chunk, 80, mx.float32)
    assert _rel(a, b) < 1e-5, _rel(a, b)


def test_mla_bf16_scores_are_bf16_rounded():
    """the score matmuls run in bf16 (qa @ lat^T, q_pe @ k_pe^T, cast to fp32 AFTER the matmul): the scores carry bf16 rounding (2^-8 relative), so any accumulation-order
    change between the T=1 GEMV and the T=5 GEMM can move a score by 1 bf16 ulp. This test only documents the magnitude on CPU (bf16 vs fp32 of the same inputs)."""
    a32 = _mla_run(1, 80, mx.float32)
    a16 = _mla_run(1, 80, mx.bfloat16)
    err = _rel(a32, a16)
    assert 1e-4 < err < 1e-1, err                                       # bf16-level error (not fp32-level), present in BOTH arms


# ---- suspect: router top-k (two routers, bias, per-expert scale) --------------------------------------------------------------------------------------------------------------------------------

def _router(E=64, D=32, seed=2):
    rng = np.random.default_rng(seed)
    router = mx.array((rng.normal(size=(2 * E, D)) / np.sqrt(D)).astype(np.float32)).astype(mx.bfloat16)
    bias = mx.array((rng.normal(size=E) * 0.02).astype(np.float32))
    scale = mx.array((1 + rng.normal(size=E) * 0.1).astype(np.float32))
    return router, bias, scale


def test_router_block_equals_rows():
    """moe_route of a 5-row block == moe_route of each row alone (selection, order, weights): the router has no cross-row logic"""
    router, bias, scale = _router()
    x = mx.array(np.random.default_rng(3).normal(size=(5, 32)).astype(np.float32)).astype(mx.bfloat16)
    sb, wb = MLXBackend().moe_route(x, top_k=8, score="sigmoid", norm=True, scale=scale, router=router, bias=bias, n_routers=2)
    for i in range(5):
        s1, w1 = MLXBackend().moe_route(x[i:i + 1], top_k=8, score="sigmoid", norm=True, scale=scale, router=router, bias=bias, n_routers=2)
        assert (np.array(s1) == np.array(sb[i:i + 1])).all()
        assert _rel(w1, wb[i:i + 1]) < 1e-6


def test_router_exact_tie_lowest_id():
    """exact ties (saturated sigmoids, zero bias) resolve to the lowest expert id for 1 row and for 5 rows (stable argsort)"""
    E, D = 16, 8
    router = mx.zeros((2 * E, D), mx.float32)
    x = mx.ones((5, D), mx.float32)
    s5, _ = MLXBackend().moe_route(x, top_k=4, score="sigmoid", norm=True, scale=1.0, router=router, bias=None, n_routers=2)
    s1, _ = MLXBackend().moe_route(x[:1], top_k=4, score="sigmoid", norm=True, scale=1.0, router=router, bias=None, n_routers=2)
    assert np.array(s1).tolist() == [[0, 1, 2, 3]]
    assert (np.array(s5) == np.array(s1)).all()


def test_router_one_ulp_flip_is_a_discontinuity():
    """DEMONSTRATES the amplifier: at the real router size, <= 1 bf16 ulp of noise on the router input (the size of a T=1 GEMV vs T=5 GEMM rounding difference upstream:
    bf16 matmuls, fp16 NAX, MLA bf16 scores) changes the selected expert SET of a few % of tokens (3.65 % measured on CPU, 2000 tokens): an O(1/top_k) jump of the MoE
    output in that layer, which then re-routes later layers of that token and feeds every later token through the KV state."""
    E, D, K, N = 512, 256, 10, 400                                      # the real router: 512 experts, top 10 (2 routers summed + bias)
    router, bias, scale = _router(E=E, D=D)
    rng = np.random.default_rng(4)
    kw = dict(top_k=K, score="sigmoid", norm=True, scale=scale, router=router, bias=bias, n_routers=2)
    x = rng.normal(size=(N, D)).astype(np.float32)
    xb = mx.array(x).astype(mx.bfloat16)
    noise = (1 + rng.uniform(-1, 1, size=(N, D)) * 2.0 ** -8).astype(np.float32)           # <= 1 bf16 ulp per element: the size of a GEMV-vs-GEMM bf16 rounding difference
    xp = (xb.astype(mx.float32) * mx.array(noise)).astype(mx.bfloat16)
    s0, w0 = MLXBackend().moe_route(xb, **kw)
    s1, w1 = MLXBackend().moe_route(xp, **kw)
    s0, s1 = np.sort(np.array(s0), 1), np.sort(np.array(s1), 1)
    flips = int((s0 != s1).any(1).sum())
    assert flips > 0, "no flip"                                          # ~5-10 % of tokens per layer flip one expert (measured on CPU); x 42 layers = most tokens re-route somewhere


# ---- the whole graph: tiny random ERNIE-5.5 on the MLX backend, Stepper T=1 vs T=5 vs T=64 (teacher-forced) ------------------------------------------------------------------------------------

def _cfg():
    import json
    base = json.load(open(os.path.join(os.path.dirname(__file__), "data", "config.json")))
    base.update(num_hidden_layers=6, hidden_size=64, head_dim=32, qk_rope_head_dim=8, num_attention_heads=4, o_groups=2, o_lora_rank=16, q_lora_rank=16,
                sliding_window=16, hybrid_mla_num_attention_heads=4, hybrid_mla_kv_lora_rank=16, hybrid_mla_qk_rope_head_dim=8, hybrid_mla_qk_nope_head_dim=8,
                hybrid_mla_v_head_dim=8, hybrid_mla_q_lora_rank=16, n_routed_experts=8, num_experts_per_tok=2, moe_latent_size=16, moe_intermediate_size=16,
                intermediate_size=32, vocab_size=96, compress_ratios=[8, 8, -2, 8, 8, -2])
    base.pop("quantization_config", None)
    return base


class _Experts:
    """packed routed experts for MlxBackend.moe_experts (down(x, sel, w)): SiTU FFN per (row, expert) in fp32, weighted sum"""
    packed = True

    def __init__(self, w1, w3, w2, beta, lb):
        self.w1, self.w3, self.w2, self.beta, self.lb = w1, w3, w2, beta, lb

    def __call__(self, x, sel, w):
        from kyojin_core.graph.block_math import glu_act
        from kyojin_core.graph.ops import get_ops
        _situ = lambda g, u, b, lb: glu_act(get_ops("mlx"), g, u, "situ", b, lb)  # noqa: E731
        xf = x.astype(mx.float32)
        out = 0
        for j in range(sel.shape[1]):
            e = sel[:, j]
            g = (self.w1[e] @ xf[:, :, None])[..., 0]
            u = (self.w3[e] @ xf[:, :, None])[..., 0]
            y = (self.w2[e] @ _situ(g, u, self.beta, self.lb)[:, :, None])[..., 0]
            out = out + y * w[:, j:j + 1].astype(mx.float32)
        return out.astype(x.dtype)


BIAS_STEP = 0.3                                                          # (random N(0, .15) biases left expert-pick gaps of 6e-5: any bf16 / fp16 rounding flipped one expert in one row, KL 0.1-0.2 for that row)


def _weights(c, dt, seed=0):
    rng = np.random.default_rng(seed)
    D, H, hd, V, hc = c["hidden_size"], c["num_attention_heads"], c["head_dim"], c["vocab_size"], c["hc_mult"]
    G, OL, QL, E, LAT, FF = c["o_groups"], c["o_lora_rank"], c["q_lora_rank"], c["n_routed_experts"], c["moe_latent_size"], c["moe_intermediate_size"]
    R, P, NO, VD = c["hybrid_mla_kv_lora_rank"], c["hybrid_mla_qk_rope_head_dim"], c["hybrid_mla_qk_nope_head_dim"], c["hybrid_mla_v_head_dim"]
    ratios, cache = c["compress_ratios"], {}
    A = lambda a: mx.array(np.asarray(a, np.float32)).astype(dt)
    r = lambda *s, sc=0.15: rng.normal(size=s) * sc

    def make(n):
        if n == "embed.weight": return A(r(V, D, sc=1.0))
        if n == "head.weight": return A(r(V, D, sc=0.3))
        if n == "final_norm.weight": return A(np.ones(D))
        if n == "head_hc.fn": return A(r(hc, hc * D, sc=0.05))
        if n == "head_hc.base": return A(r(hc, sc=0.1))
        if n == "head_hc.scale": return A([1.0])
        if n == "multimax.ranges": return A([-8., 8., -12., 12.])
        if n == "multimax.ts": return A([0.1, 0.1, 0.01, 0.01])
        _, L, rest = n.split(".", 2)
        mla = ratios[int(L)] == -2
        if rest.startswith("hc."):
            f = rest.split(".")[2]
            return {"fn": lambda: A(r((2 + hc) * hc, hc * D, sc=0.05)), "base": lambda: A(r((2 + hc) * hc, sc=0.1)), "scale": lambda: A([0.5, 0.5, 0.5])}[f]()
        if rest == "moe.w2":
            beta, lb = float(c["activation_situ_beta"]), float(c["activation_situ_linear_beta"])
            return _Experts(A(r(E, FF, LAT)), A(r(E, FF, LAT)), A(r(E, LAT, FF)), beta, lb)
        if rest in ("moe.w1", "moe.w3"):
            return A([0.0])                                              # unused: the packed object in down= carries the experts
        t = {"input_norm.weight": (D,), "post_norm.weight": (D,), "attn.q_a.weight": (QL, D), "attn.q_a_norm.weight": (QL,), "attn.vha_U": (H, 2), "attn.vha_V": (H, 2),
             "mlp.gate.weight": (FF * 2, D), "mlp.up.weight": (FF * 2, D), "mlp.down.weight": (D, FF * 2), "moe.fc1": (LAT, D), "moe.fc2": (D, LAT),
             "moe.latent_norm.weight": (LAT,), "moe.shared.gate": (FF * 2, D), "moe.shared.up": (FF * 2, D), "moe.shared.down": (D, FF * 2),
             "moe.router": (2 * E, D), "moe.bias": (E,), "moe.scale": (E,), "attn.sinks": (H,), "attn.o_b.weight": (D, G * OL), "attn.o.weight": (D, H * VD),
             "attn.q_b.weight": (H * (NO + P) if mla else H * hd, QL), "attn.gate.weight": (H * VD if mla else G * OL, QL), "attn.kv_a.weight": (R + P, D),
             "attn.kv_a_norm.weight": (R,), "attn.k_b": (H, R, NO), "attn.v_b": (H, VD, R), "attn.kv.weight": (hd, D), "attn.kv_norm.weight": (hd,), "attn.ckv": (hd, D),
             "attn.cgate": (hd, D), "attn.cape": (8, hd), "attn.cnorm": (hd,), "attn.o_a.weight": (G * OL, H * hd // G)}
        s = t[rest]
        if rest == "moe.bias":                                           # selection bias spread by BIAS_STEP per expert: the top-k gap stays far above the 16-bit rounding of the router scores
            return A(np.random.default_rng(seed * 1000 + int(L)).permutation(E) * BIAS_STEP)
        if rest.endswith("norm.weight") or rest in ("moe.scale", "attn.cnorm"):
            return A(np.ones(s) + r(*s, sc=0.05))
        return A(r(*s, sc=0.3 if rest.startswith("attn.vha") else 0.15))

    def w(n):
        n = legacy_name(n, len(ratios))
        if n not in cache:
            cache[n] = make(n)
        return cache[n]
    return w


def _stepper(dt, compile=True):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import new_state_fixed
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.graph.builders import build
    from kyojin_core.graph.builders import hc_hybrid as B55
    from kyojin_core.graph.exec import Executor
    c = _cfg()
    keep = B55.map_config
    B55.map_config = lambda c: None                                      # the strict checks pin the 43-layer 4096-wide model (as tests/ernie55/test_sessions.py)
    try:
        g = build(c)
    finally:
        B55.map_config = keep
    return Stepper(Executor(g, MLXBackend(), _weights(c, dt), new_state_fixed(128)), chunk=256, compile=compile)


def _reset(st):
    for s in st.ex.state.values():
        if isinstance(s, dict):
            s.clear()
    st.n = 0


def _teacher(st, ids, chunk):
    """mac_verify_kl.logits_t1 / logits_tn on the toy: token 0 eager prefill, then T=1 steps (rows last) or chunks (rows all)"""
    _reset(st)
    rows = [st.prefill(ids[:1])[-1:]]
    mx.eval(rows[0])
    body = ids[1:]
    for a in range(0, len(body), chunk):
        part = body[a:a + chunk]
        out = st.step(part, rows="last" if chunk == 1 else "all")
        mx.eval(out)
        rows.append(out[-len(part):] if chunk > 1 else out[-1:])
    return mx.concatenate(rows, 0).astype(mx.float32)


def _kl(l1, l2):
    a = l1 - mx.logsumexp(l1, axis=-1, keepdims=True)
    b = l2 - mx.logsumexp(l2, axis=-1, keepdims=True)
    kl = mx.sum(mx.exp(a) * (a - b), axis=-1)
    return np.array(kl), np.array(mx.argmax(l1, -1) == mx.argmax(l2, -1))


IDS = [int(i) for i in np.random.default_rng(7).integers(0, 96, size=60)]


@pytest.mark.parametrize("chunk", [5, 64])
def test_toy_graph_teacher_forced_fp32(chunk, monkeypatch):
    """whole ERNIE-5.5 graph (mHC fallback gates, HCA ratio 8 / window 16, MLA fixed cap, latent MoE, hyper head, multimax), fp32 weights: T=1 compiled stepping vs
    T=5 compiled chunks (rows all) vs one eager 64-row chunk. Logic bugs (positions, masks, ring / pool order, compile cache) would show up as KL >> 1e-6."""
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")                      # the default stream is fp16 since 4df15fcc1 (V1 numerics): this fp32-exactness check pins fp32
    st = _stepper(mx.float32)
    l1, ln = _teacher(st, IDS, 1), _teacher(st, IDS, chunk)
    kl, top = _kl(l1[1:], ln[1:])
    assert kl.max() < 1e-5 and top.all(), (kl.max(), top.mean())         # measured 6e-7 (T5) / 9e-7 (T64)


def test_toy_graph_teacher_forced_bf16():
    """same graph, bf16 weights (real dtypes): differences are bf16-rounding sized; the KL stays tiny on CPU (CPU matmul is row-invariant enough), so on CPU the
    graph shows NO T=1 vs T=5 spike -- the Mac spikes need a GPU-only source (see the doc)."""
    st = _stepper(mx.bfloat16)
    l1, l5 = _teacher(st, IDS, 1), _teacher(st, IDS, 5)
    kl, top = _kl(l1[1:], l5[1:])
    assert kl.max() < 1e-3, (kl.max(), top.mean())
