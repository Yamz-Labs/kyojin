"""CED prefill (kyojin_core/engine/ced.py): layout rule on the config, tail choice, the residual row cut only while a CED chunk is live."""
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.engine import ced as C  # noqa: E402


def _cfg(**kw):
    n = kw.pop("n", 8)
    mid = n // 2
    c = {"num_hidden_layers": n, "sliding_window": 4, "compress_ratios": [0, 4, 128, 4][:mid] + [4] * max(0, mid - 4) + [1] * (n - mid),
         "kv_source_layer_ids": [1, 2, mid], "index_source_layer_ids": [1, mid], "engram_layer_ids": [1], "candidate_source_layer_id": mid}
    c.update(kw)
    return c


def test_layout_rule():
    assert C.explain(_cfg()) is None
    lay = C.layout(_cfg())
    assert (lay.mid, lay.n_layers, lay.window) == (4, 8, 4)
    assert C.receptive_rows(lay) == 4 * 3 + 4
    assert "even split" in C.explain(_cfg(n=7, compress_ratios=[1] * 7))
    assert "Engram" in C.explain(_cfg(engram_layer_ids=[1, 5]))
    assert "compress ratio 1" in C.explain(_cfg(compress_ratios=[0, 4, 4, 4, 1, 1, 4, 1]))
    assert "KV source after" in C.explain(_cfg(kv_source_layer_ids=[1, 4, 6]))
    assert "not a KV and index source" in C.explain(_cfg(index_source_layer_ids=[1]))
    assert "no sliding window" in C.explain(_cfg(sliding_window=0))


def test_tail_rows():
    lay = C.layout(_cfg())
    assert C.tail_rows(lay, "") == 4 and C.tail_rows(lay, "exact") == 16 and C.tail_rows(lay, "9") == 9
    with pytest.raises(ValueError):
        C.tail_rows(lay, "3")


def test_states_tail():
    class State:
        def __init__(self, spec):
            self.spec = spec
    prev = C.ON
    try:
        C.set_on(True)
        assert C.states_tail({}) == 0 and C.states_tail({"a": None, "b": {"k": 1}, "c": State(None), "d": State({"x": 1})}) == 0
        st = {"a": None, "b": State({"mla_dsa": _cfg()})}
        assert C.states_tail(st) == C.tail_rows(C.layout(_cfg()))
        assert C.states_tail({"b": State({"mla_dsa": _cfg(sliding_window=0)})}) == 0
        C.set_on(False)
        assert C.states_tail(st) == 0
    finally:
        C.set_on(prev)


def test_plan_follows_switch():
    cfg = _cfg()
    prev = C.ON
    try:
        C.set_on(False)
        assert C.plan(cfg) is None
        C.set_on(True)
        assert C.plan(cfg) == C.layout(cfg)
        assert C.plan(_cfg(n=7, compress_ratios=[1] * 7)) is None
    finally:
        C.set_on(prev)


def test_residual_cut_only_while_live():
    from kyojin_core.graph.hc_fused import cut_rows as _ced_cut

    class Cache:
        pass

    x, post, comb = mx.arange(10 * 2).reshape(10, 2), mx.arange(10 * 2).reshape(10, 2), mx.zeros((10, 2, 2))
    out = mx.zeros((4, 3))
    cache = Cache()
    C.clear(cache)
    assert _ced_cut(out, x, post, comb)[0].shape[0] == 10            # no live chunk: untouched (a mismatch stays the caller's error)
    ctx = C.start(cache, 10, 100, 4)
    assert (ctx.s_t, cache._ced is ctx) == (106, True)
    xc, pc, cc = _ced_cut(out, x, post, comb)
    assert xc.shape[0] == pc.shape[0] == cc.shape[0] == 4 and xc[0].tolist() == x[6].tolist()
    assert _ced_cut(mx.zeros((5, 3)), x, post)[0].shape[0] == 10     # another row count: no cut
    C.clear(cache)
    assert cache._ced is None and _ced_cut(out, x, post, comb)[0].shape[0] == 10


class _Dsa:
    """a decoder-half state as the stepper sees it"""
    def __init__(self, cache, n):
        self.spec, self.cache, self.n = {"mla_dsa": _cfg()}, cache, n


def _reader(st_n, rows, chunk, follow, on=True, half_read=0):
    """the forwards StepperRead plans for `rows` prompt rows: [(rows, ends at the midpoint)]"""
    from types import SimpleNamespace as NS
    from kyojin_core.engine import stepper_ops as S
    cache = NS(resets=0)
    cache.reset_handoff = lambda: setattr(cache, "resets", cache.resets + 1)
    be, seen = NS(), []
    states = {f"kv{i}": _Dsa(cache, st_n) for i in range(2)}
    st = NS(ex=NS(be=be, state=states), chunk=chunk, aux=(), aux_rows=[], n=st_n, half_read=half_read, cache_policy=(0, 0), _set_live=lambda n: None, _eval_state=lambda out: None)
    st.o = NS(int32=list, span=lambda a, b: (a, b), flush_lane=lambda st: None)
    st.drop_caps = lambda: None

    def run(toks, pos, tail_keep=None):
        seen.append((len(toks), be._ced_half))
        if be._ced_half:
            raise C.HalfRead
        for v in states.values():
            v.n += len(toks)
        return "logits"
    st._run = run
    prev = C.ON
    C.set_on(on)
    try:
        out = S.prefill(st, list(range(rows)), None, None, st.cache_policy, follow)
    finally:
        C.set_on(prev)
    assert st.n == st_n + rows and all(v.n == st.n for v in states.values())
    assert st.half_read == (4 if seen[-1][1] else 0) and (out is None) == bool(st.half_read)
    return seen


def test_half_reads_only_ahead_of_a_chunk_that_rewrites_the_rings():
    # window = tail = 4: a chunk ends at its midpoint only when the next one reads more than 4 rows
    assert _reader(0, 30, 10, 0) == [(10, True), (10, True), (10, False)]
    assert _reader(7, 25, 10, 0) == [(10, True), (10, True), (5, False)]
    assert _reader(0, 24, 10, 0) == [(10, True), (10, False), (4, False)]      # the last chunk reads the rings: the one before it runs whole
    assert _reader(0, 10, 10, 5) == [(10, True)] and _reader(0, 10, 10, 4) == [(10, False)]
    assert _reader(0, 4, 10, 10) == [(4, False)]                               # no cut on a chunk of the tail or less
    assert _reader(0, 30, 10, 0, on=False) == [(10, False)] * 3


def test_a_half_read_state_goes_on_with_more_rows_than_the_tail_only():
    assert _reader(8, 5, 10, 0, half_read=4) == [(5, False)] and _reader(8, 5, 10, 9, half_read=4) == [(5, True)]
    with pytest.raises(RuntimeError, match="more than 4 rows"):
        _reader(8, 4, 10, 0, half_read=4)


def test_flags_declared():
    from kyojin_core.ext.mlx import flags as F
    assert F.FLAGS["ced"].env == "KYOJIN_CED" and F.FLAGS["ced"].default == "1"
    assert F.FLAGS["ced_tail"].env == "KYOJIN_CED_TAIL"
