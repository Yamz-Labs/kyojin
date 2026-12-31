"""spec auto-off (GraphSpec.vram_off) must not feed the head during prefill: its prefill_chunk grows the head KV and leaks the free VRAM the auto-off protected"""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec.graph_spec import GraphSpec  # noqa: E402


class _Dr:
    def __init__(self):
        self.calls = 0

    def prefill_chunk(self, taps, start):
        self.calls += 1

    def mark_prefix(self, *a):
        self.calls += 1


class _Ex:
    be = None


def _run(vram_off):
    gs = GraphSpec.__new__(GraphSpec)
    gs.taps, gs.dr, gs.ex, gs.vram_off, gs._handoff_pos = ["t"], _Dr(), _Ex(), vram_off, None
    gs._prefill_chunk = lambda n=0: 4
    gs._rows = lambda part, a, verify=False: {"t": torch.zeros(len(part), 2), "logits": torch.zeros(len(part), 5)}
    gs.prefill(list(range(10)))
    return gs.dr.calls


def test_head_fed_when_spec_on():
    assert _run(False) > 0


def test_head_not_fed_when_vram_off():
    assert _run(True) == 0


def test_cuda_fastref_has_tq_decode():
    from kyojin_core.backends.cuda.backend import _FastRef
    assert hasattr(_FastRef, "attn_tq_decode")


def test_trim_alloc_cache_cpu_noop():
    from kyojin_core.graph.sessions import trim_alloc_cache
    assert trim_alloc_cache() in (True, False)


def test_vram_off_request_runs_on_the_plain_decoder(monkeypatch):
    """a session whose head does not fit (vram_off after _reserve) serves the request through PlainDecode (its T = 1 graph), not the one-row spec rounds"""
    import kyojin_core.spec.graph_spec as G

    seen = {}

    class _PD:
        def __init__(self, ex, graph=None, copy=None):
            seen["init"] = (ex, graph)

        def generate(self, ids, n_new, **kw):
            seen["gen"] = (list(ids), n_new, kw["cached"], kw["pick"])
            return [7]

    monkeypatch.setattr(G, "PlainDecode", _PD)
    monkeypatch.setattr(G, "arm_states", lambda *a, **k: None)
    monkeypatch.setattr(G, "reset_states", lambda *a, **k: None)

    class _Dr2:
        depth = 3

        def reset(self, ids):
            pass

    class _Ex2:
        state = None
        be = None

    gs = GraphSpec.__new__(GraphSpec)
    gs.dr, gs.ex, gs.vram_off, gs._used, gs._hb, gs.graph, gs.conf, gs.pcap, gs.vdepth, gs.depth = _Dr2(), _Ex2(), False, False, 0, True, False, 0, 3, 3
    gs._reserve = lambda n: setattr(gs, "vram_off", True)
    assert gs.generate([1, 2, 3], 5, cached=0) == [7]
    assert seen["gen"] == ([1, 2, 3], 5, 0, None) and seen["init"] == (gs.ex, True)
    pd = gs._pd
    assert pd._used is True and gs._plain_decoder() is pd


def test_warmup_times_verify_rows_with_distinct_tokens(monkeypatch):
    """the verify cost seeds come from rows of DISTINCT tokens (the prompt's own, a window per pass): a MoE reads the union of the rows' experts, a repeated token
    reads one row's, so seeding with [last] x R under-prices the rows the controller has not measured yet"""
    import kyojin_core.spec.graph_spec as G
    import kyojin_core.backends.cuda.graph_decode as GD

    seen = {}

    class _G:
        warm, seen_n = 0, 0
        seen = 0

        def __init__(self, rows):
            self.rows = rows

        def run(self, toks, p):
            seen.setdefault(self.rows, []).append(list(toks))
            return {"tokens": torch.zeros(len(toks), dtype=torch.long), "logits": torch.zeros(len(toks), 4)}

    for nm in ("arm_states", "reset_states", "_sync"):
        monkeypatch.setattr(G, nm, lambda *a, **k: None)
    monkeypatch.setattr(GD, "reserve", lambda *a, **k: None)

    class _Dr:
        def reset(self, ids):
            pass

    class _Cost:
        def seed(self, c):
            seen["cost"] = dict(c)

    gs = GraphSpec.__new__(GraphSpec)
    gs.graph, gs._used, gs._hb, gs.vdepth, gs.vram_off, gs.dr, gs.cost = True, False, 0, 3, False, _Dr(), _Cost()
    gs.ex = type("E", (), {"state": {}, "be": None})()
    gs._g, gs._padded = {}, {}                              # no graph yet: the timed passes must still run at their own width, never padded
    gs.prefill = lambda ids, **k: (0, None)
    gs._reserve = lambda n: None
    gs._gd = lambda rows: _G(rows)
    gs.warmup([5, 6, 7, 8, 9, 10], extra=4)
    assert sorted(seen["cost"]) == [1, 2, 3, 4]
    for rows in (1, 2, 3, 4):
        assert len(seen[rows]) == 6 and all(len(set(t)) == rows and set(t) <= {5, 6, 7, 8, 9, 10} for t in seen[rows])
