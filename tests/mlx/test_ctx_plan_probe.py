"""ctx plan probe (server/mlx_engine.MlxEngine._probe_memory): the growth per token is what the second prompt piece added to the growing states,
not their total over the rows read: arrays a growing state allocates once (a window ring, a fixed slab) are no per-token cost (12-12: a
compressed cache growing 4.4 KiB/token read as 150 KiB/token, its 2.3 GiB of fixed arrays spread over 16K rows)."""
import types

import pytest

mx = pytest.importorskip("mlx.core")

PER_TOKEN = 64          # fp16 elements per token of the growing part
FIXED = 1 << 20         # fp16 elements allocated once by the same state


class _St:
    def __init__(self):
        self.ex = types.SimpleNamespace(state={"kv0": {"ring": None, "rows": []}, "fixed1": {"k": mx.zeros((4096,), dtype=mx.float16)}})

    def rebuild(self):
        return _St()

    def prefill(self, ids):
        s = self.ex.state["kv0"]
        if s["ring"] is None:
            s["ring"] = mx.zeros((FIXED,), dtype=mx.float16)
        s["rows"].append(mx.zeros((len(ids) * PER_TOKEN,), dtype=mx.float16))
        return mx.zeros((1,))


def test_probe_growth_is_the_delta(monkeypatch):
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.server import mlx_meta
    monkeypatch.setattr(mlx_meta, "probe_ids", lambda cfg, n: list(range(n)))
    eng = ME.MlxEngine.__new__(ME.MlxEngine)
    eng.st, eng._cfg, eng.log = _St(), {}, (lambda *_: None)
    got = eng._probe_memory(1024, ["kv0"])
    assert got is not None
    g, t_fixed, t_key = got
    assert g == PER_TOKEN * 2                                   # bytes per token of the growing part only, the 2 MiB ring excluded
    none = eng._probe_memory(1024, [])
    assert none is not None and none[0] == 0.0                  # no growing state: no growth


class _Cold(_St):
    """a stepper whose first piece peaks lower than every later one (nothing to read yet: no indexer pass, empty allocator), later pieces flat"""

    def rebuild(self):
        c = _Cold()
        c.n = 0
        return c

    def prefill(self, ids):
        self.n += 1
        scratch = mx.ones(((1 << 20) if self.n == 1 else (3 << 20),), dtype=mx.float16) * 2     # a transient the next eval frees
        mx.eval(scratch)
        del scratch
        return super().prefill(ids)


def test_probe_cold_first_piece_is_no_per_key_slope(monkeypatch):
    """12-17 DS4.1 Mac: the 1 -> 2 piece step (43 KiB/key) is a one-time offset, not a slope; served peak per piece is flat to 1.8 KiB/key"""
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.server import mlx_meta
    monkeypatch.setattr(mlx_meta, "probe_ids", lambda cfg, n: list(range(n)))
    eng = ME.MlxEngine.__new__(ME.MlxEngine)
    eng.st, eng._cfg, eng.log = _Cold(), {}, (lambda *_: None)
    g, t_fixed, t_key = eng._probe_memory(1024, ["kv0"])
    assert t_key < 64                                           # bytes per key; the cold step would read ~4 KiB/key here


class _Slope(_St):
    """a stepper whose piece peak grows with the keys read (scores over every key): 32 fp16 values per key per piece row"""

    def rebuild(self):
        c = _Slope()
        c.read = 0
        return c

    def prefill(self, ids):
        self.read += len(ids)
        scratch = mx.ones((self.read * 32 * len(ids),), dtype=mx.float16) * 2
        mx.eval(scratch)
        del scratch
        return super().prefill(ids)


def test_probe_real_per_key_slope_is_kept(monkeypatch):
    from kyojin_core.server import mlx_engine as ME
    from kyojin_core.server import mlx_meta
    monkeypatch.setattr(mlx_meta, "probe_ids", lambda cfg, n: list(range(n)))
    eng = ME.MlxEngine.__new__(ME.MlxEngine)
    eng.st, eng._cfg, eng.log = _Slope(), {}, (lambda *_: None)
    g, t_fixed, t_key = eng._probe_memory(1024, ["kv0"])
    assert 0.8 * 1024 * 64 <= t_key <= 1.2 * 1024 * 64          # 1024 rows x 32 values x 2 bytes per key
