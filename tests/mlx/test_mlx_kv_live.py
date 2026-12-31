"""Fixed-KV decode reads the live rows only (Stepper._set_live: bucket = LIVE_MIN * 2^k >= the rows written, a static bound per traced program).
Gate: BIT-EXACT vs the whole-capacity read (live_bucket forced to None) at the same live length, for GQA (attn_gqa), the bias-sink global layer and MLA
(compiled Stepper on the ERNIE toy, crossing several buckets), and the compiled programs are keyed per bucket."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def _gqa_decode(live, cap=64, n_prompt=11, steps=9, window=0, seed=0):
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import FixedMlaKV
    mx.set_default_device(mx.cpu)
    be, st = MLXBackend(), FixedMlaKV(cap, {"kind": "kv"})
    H, KV, D = 4, 2, 16
    rng = np.random.default_rng(seed)
    r = lambda T, n: mx.array(rng.standard_normal((T, n)).astype(np.float32))
    be.attn_gqa(r(n_prompt, H * D), r(n_prompt, KV * D), r(n_prompt, KV * D), mx.arange(n_prompt), n_head=H, n_kv=KV, head_dim=D, window=window, state=st)
    outs = []
    for i in range(steps):
        n = n_prompt + i
        st.live = live(n + 1) if live else None
        o = be.attn_gqa(r(1, H * D), r(1, KV * D), r(1, KV * D), mx.array([n]), n_head=H, n_kv=KV, head_dim=D, window=window, state=st)
        outs.append(np.array(o))
    return outs


@pytest.mark.parametrize("window", [0, 6])
def test_gqa_live_rows_bit_exact(window):
    full = _gqa_decode(None, window=window)
    got = _gqa_decode(lambda n: 16 if n <= 16 else 32, window=window)  # power-of-two buckets, as the Stepper sets them
    assert all(np.array_equal(a, b) for a, b in zip(full, got))
    same = _gqa_decode(None, cap=32, window=window)                    # today's read with a capacity equal to the bucket
    assert all(np.array_equal(a, b) for a, b in zip(same, _gqa_decode(lambda n: 32, window=window)))


def test_bias_sink_global_live_rows_bit_exact():
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import FixedBiasSinkKV
    mx.set_default_device(mx.cpu)
    H, KV, D, ext, cap = 4, 2, 16, 3, 48

    def run(live):
        be, st = MLXBackend(), FixedBiasSinkKV(cap, {"kind": "kv", "bias_sink": True})
        rng = np.random.default_rng(1)
        r = lambda *s: mx.array(rng.standard_normal(s).astype(np.float32))
        n0 = 10
        be.attn_gqa_bias_sink(r(n0, H * D), r(n0, KV * D), r(n0, KV * D), r(n0, H, ext), r(n0, H), mx.arange(n0), n_head=H, n_kv=KV, head_dim=D,
                              glob=True, window=0, ext=ext, state=st)
        outs = []
        for i in range(8):
            n = n0 + i
            st.live = live(n + 1) if live else None
            outs.append(np.array(be.attn_gqa_bias_sink(r(1, H * D), r(1, KV * D), r(1, KV * D), r(1, H, ext), r(1, H), mx.array([n]), n_head=H, n_kv=KV,
                                                       head_dim=D, glob=True, window=0, ext=ext, state=st)))
        return outs
    full = run(None)
    assert all(np.array_equal(a, b) for a, b in zip(full, run(lambda n: 16 if n <= 16 else 32)))


from kyojin_core.engine.scheduler import live_bucket as _LIVE_BUCKET


def _greedy(monkeypatch, live_on, n_new=40):
    from tests.server.test_mlx_engine_smoke import _stepper
    from kyojin_core.backends import mlx_stepper as MS
    monkeypatch.setattr(MS.ops, "LIVE_MIN", 4)
    monkeypatch.setattr(MS.ops, "live_bucket", _LIVE_BUCKET if live_on else (lambda n, sub=1, lmin=None: None))   # re-set on every call: the off run must not leak into the on run
    st = _stepper()
    lg = st.prefill([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])            # 11 rows: a short (3-row) last piece reads the fixed KV too
    logits = [np.array(lg[-1])]
    t = int(mx.argmax(lg[-1]).item())
    for _ in range(n_new):
        lg = st.step([t])
        logits.append(np.array(lg[-1]))
        t = int(mx.argmax(lg[-1]).item())
    return logits, st


def test_compiled_stepper_live_buckets_bit_exact(monkeypatch):
    """ERNIE toy (MLA fixed KV, cap 160): 40 compiled decode steps from 11 to 51 rows cross the sub-4 buckets (16, 24, 32, 40, ..., 64); every logit row equals the
    whole-capacity run bit for bit; one program per (rows, bucket)"""
    full, st0 = _greedy(monkeypatch, False)
    got, st1 = _greedy(monkeypatch, True)
    assert all(np.array_equal(a, b) for a, b in zip(full, got))
    assert {k[3] for k in st0.progs} == {None}
    assert {k[3] for k in st1.progs} == {_LIVE_BUCKET(n, 4, 4) for n in range(11, 52)}
    lives = {getattr(v, "live", "unset") for v in st1.ex.state.values() if getattr(v, "fixed", False)}
    assert lives == {_LIVE_BUCKET(51, 4, 4)}


def test_set_live_caps_at_the_capacity_and_turns_off(monkeypatch):
    from tests.server.test_mlx_engine_smoke import _stepper, CAP
    from kyojin_core.backends import mlx_stepper as MS
    monkeypatch.setattr(MS.ops, "LIVE_MIN", 4)
    st = _stepper()
    st.prefill([5, 6, 7])
    fixed = [v for v in st.ex.state.values() if getattr(v, "fixed", False)]
    assert fixed
    assert st._set_live(CAP + 50) == _LIVE_BUCKET(CAP + 50, 4, 4) > CAP and {v.live for v in fixed} == {CAP}
    monkeypatch.setattr(MS.ops, "live_bucket", lambda n, sub=1, lmin=None: None)
    assert st._set_live(20) is None and {v.live for v in fixed} == {None}


def test_gqa_reads_only_the_bound():
    """the bound is really applied: a (wrong) bound below the written rows changes the output (so the bit-exact tests above are not vacuous)"""
    full = _gqa_decode(None, n_prompt=20, steps=2)
    cut = _gqa_decode(lambda n: 16, n_prompt=20, steps=2)
    assert not np.array_equal(full[0], cut[0])
