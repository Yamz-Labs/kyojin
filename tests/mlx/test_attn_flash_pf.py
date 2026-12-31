"""attn_flash_pf: generic GQA flash prefill kernel (NAX) vs the fp32 mx reference: bias / sink / window / prefix, fp16 and bf16."""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.ext.mlx import attn_flash_pf as AF  # noqa: E402
from tests.mlx.attn_oracles import flash_pf  # noqa: E402


def _case(T, P, H, KV, hd, ext, window, bias, sink, dt, seed=0, ring=False):
    mx.random.seed(seed)
    S = P + T
    q = (mx.random.normal((T, H, hd)) * 0.6).astype(mx.float32)
    k = (mx.random.normal((S, KV, hd)) * 0.6).astype(dt)
    v = mx.random.normal((S, KV, hd)).astype(dt)
    p0 = 3 * P if ring else P
    qpos = mx.arange(p0, p0 + T).astype(mx.float32)
    if ring:      # prefix = a ring buffer: shuffled positions inside (p0 - P, p0], plus one empty slot (1e9)
        pre = mx.random.permutation(mx.arange(p0 - P, p0)).astype(mx.float32)
        pre = mx.where(mx.arange(P) == P // 2, 1e9, pre)
    else:
        pre = mx.arange(0, P).astype(mx.float32)
    kpos = mx.concatenate([pre, qpos])
    tab = (mx.random.normal((T, H, ext)) * 0.5).astype(mx.float32) if bias else None
    sinks = mx.random.normal((T, H)).astype(mx.float32) if sink else None
    return q, k, v, qpos, kpos, tab, sinks


@pytest.mark.parametrize("dt", ["f16", "bf16"])
@pytest.mark.parametrize("T,P,window,bias,sink,ring", [
    (100, 0, 0, True, True, False),
    (130, 37, 0, True, True, False),
    (200, 64, 48, True, True, True),
    (77, 0, 30, False, False, False),
    (256, 300, 0, False, True, False),
    (64, 129, 100, True, False, True),
])
def test_flash_pf_matches_reference(dt, T, P, window, bias, sink, ring):
    with mx.stream(mx.gpu):
        if not AF.enabled():
            pytest.skip("no neural accelerators")
        d = {"f16": mx.float16, "bf16": mx.bfloat16}[dt]
        q, k, v, qpos, kpos, tab, sinks = _case(T, P, 6, 2, 128, 50, window, bias, sink, d, ring=ring)
        ref = flash_pf(q.astype(d), k, v, qpos, kpos, scale=128 ** -0.5, tab=tab, sinks=sinks, window=window)
        out = AF.attend(q, k, v, qpos, kpos, scale=128 ** -0.5, tab=tab, sinks=sinks, window=window)
        mx.eval(ref, out)
        err = float(mx.max(mx.abs(out - ref)))
        scale_ = float(mx.max(mx.abs(ref)))
        assert err <= 2e-2 * max(scale_, 1.0), (err, scale_)


def _head_major(q, k, v, extra, seed=1):
    """q [T, H, hd] -> [H, T, hd]; k / v [S, KV, hd] -> a [KV, S + extra, hd] cache whose rows past S hold garbage (must stay unread)."""
    mx.random.seed(seed)
    S, KV, hd = k.shape
    junk = (mx.random.normal((extra, KV, hd)) * 30).astype(k.dtype)
    kc = mx.concatenate([k, junk], axis=0).transpose(1, 0, 2)
    vc = mx.concatenate([v, junk], axis=0).transpose(1, 0, 2)
    return q.transpose(1, 0, 2), mx.contiguous(kc), mx.contiguous(vc)


@pytest.mark.parametrize("hd,H,KV,T,P,window,sink", [
    (64, 6, 3, 120, 17, 0, "head"),
])
def test_flash_pf_head_major(hd, H, KV, T, P, window, sink):
    """Head-major caches (q [H, T, hd], k / v [KV, cap, hd] read in place, n_keys live rows), hd 64, per-head sinks [H]."""
    with mx.stream(mx.gpu):
        if not AF.enabled():
            pytest.skip("no neural accelerators")
        d = mx.bfloat16
        q, k, v, qpos, kpos, _, sinks = _case(T, P, H, KV, hd, 1, window, False, sink == "row", d)
        if sink == "head":
            sinks = mx.random.normal((H,)).astype(mx.float32) * 2
        qh, kc, vc = _head_major(q, k, v, extra=29)
        assert AF.supported(qh.astype(d), kc, vc, None, sinks, head_major=True)
        ref = flash_pf(q.astype(d), k, v, qpos, kpos, scale=hd ** -0.5, sinks=sinks, window=window)
        out = AF.attend(qh, kc, vc, qpos, kpos, scale=hd ** -0.5, sinks=sinks, window=window, head_major=True, n_keys=P + T)
        mx.eval(ref, out)
        err = float(mx.max(mx.abs(out - ref)))
        assert err <= 2e-2 * max(float(mx.max(mx.abs(ref))), 1.0), err


_CASES = [(130, 37, 0, True, True, False), (200, 64, 48, True, True, True), (77, 0, 30, False, False, False)]
_MUTANTS = {
    "sink_dropped": ("if (HAS_SINK && r < nr)", "if (false && r < nr)"),
    "window_off_by_one": ("(WIN > 0 && d >= WIN)", "(WIN > 0 && d > WIN)"),
    "bias_index_shift": ("tab[tb[e] + d]", "tab[tb[e] + max(d - 1, 0)]"),
    "no_rescale": ("O.template row_bin_op<MulOp>(al);", ""),
    "kv_head_map": ("const int g = h / (H / KV);", "const int g = h % KV;"),
    "causal_open": ("(df < 0.0f ||", "(df < -1.0f ||"),
    "prefix_skipped": ("const bool use_pre = P > 0 &&", "const bool use_pre = false &&"),
    "kv_head_stride": ("const ulong qh = ulong(params[10]), kh = ulong(params[11]), vh = ulong(params[12]);",
                       "const ulong qh = ulong(params[10]), kh = ulong(params[11]), vh = ulong(params[11]) / 2;"),
    "head_sink_row": ("const int srow = params[13];", "const int srow = params[13] + (params[13] == 0 ? 1 : 0);"),
}


def _max_rel_err(dt):
    worst = 0.0
    for (T, P, window, bias, sink, ring) in _CASES:
        q, k, v, qpos, kpos, tab, sinks = _case(T, P, 6, 2, 128, 50, window, bias, sink, dt, ring=ring)
        ref = flash_pf(q.astype(dt), k, v, qpos, kpos, scale=128 ** -0.5, tab=tab, sinks=sinks, window=window)
        out = AF.attend(q, k, v, qpos, kpos, scale=128 ** -0.5, tab=tab, sinks=sinks, window=window)
        worst = max(worst, float(mx.max(mx.abs(out - ref))) / max(float(mx.max(mx.abs(ref))), 1.0))
    # the head-major path (hd 256, per-head sinks, garbage rows past the live keys) under the same mutants
    q, k, v, qpos, kpos, _, _ = _case(96, 40, 4, 2, 256, 1, 0, False, False, dt)
    sinks = mx.random.normal((4,)).astype(mx.float32) * 2
    qh, kc, vc = _head_major(q, k, v, extra=21)
    ref = flash_pf(q.astype(dt), k, v, qpos, kpos, scale=256 ** -0.5, sinks=sinks)
    out = AF.attend(qh, kc, vc, qpos, kpos, scale=256 ** -0.5, sinks=sinks, head_major=True, n_keys=136)
    worst = max(worst, float(mx.max(mx.abs(out - ref))) / max(float(mx.max(mx.abs(ref))), 1.0))
    return worst


@pytest.mark.parametrize("name", sorted(_MUTANTS))
def test_mutant_killed(name, monkeypatch):
    with mx.stream(mx.gpu):
        if not AF.enabled():
            pytest.skip("no neural accelerators")
        old, new = _MUTANTS[name]
        assert AF._SOURCE.count(old) == 1, name
        monkeypatch.setattr(AF, "_SOURCE", AF._SOURCE.replace(old, new))
        AF._kernel.cache_clear()
        try:
            err = _max_rel_err(mx.float16)
        finally:
            AF._kernel.cache_clear()
        assert err > 2e-2, f"mutant {name} survived (max rel err {err:.2e})"
