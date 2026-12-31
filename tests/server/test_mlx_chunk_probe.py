"""Measured prefill-chunk guard (server/mlx_engine.probe_chunk): when the static per-row constant would cut the default chunk (HEAVY_ROW_BYTES
10 MiB on GLM-5.3 FP4: 8192 -> 4096 with 73.7 GiB free), two short probe pieces measure the real prefill peak and extrapolate the full chunk.
CPU only: a fake mx counts active / peak bytes."""
import pytest

from kyojin_core.engine import startup
from kyojin_core.engine import runtime_iface as RI
from kyojin_core.server import mlx_engine as ME
from kyojin_core.backends import mlx_memory
from kyojin_core.server import mlx_meta

GIB, MIB = 2 ** 30, 2 ** 20


class FakeMx:
    """active = weights + persistent chunk-sized buffers (kept after a piece, sized by the largest piece seen); a piece of n rows peaks at
    active + n * row + quad * n * n during the run"""

    def __init__(self, weights=169 * GIB, row=0, persist=0, quad=0, fixed=0):
        self.active, self.peak = weights, weights
        self.row, self.persist, self.quad, self.fixed = row, persist, quad, fixed
        self.kept = 0
        self.calls = []
        RI._REGISTRY["mlx"] = self                 # probe_chunk reads the allocator through the runtime hooks

    def active_bytes(self):
        return self.active

    def peak_bytes(self):
        return self.peak

    def reset_peak(self):
        self.peak = self.active

    def empty_cache(self):
        pass

    def run(self, n):
        self.calls.append(n)
        grow = max(0, n * self.persist - self.kept)
        self.kept += grow
        self.active += grow
        self.peak = max(self.peak, self.active + self.fixed + n * self.row + self.quad * n * n)


@pytest.fixture(autouse=True)
def _no_total_cap(monkeypatch, request):
    """the older cases test the free-memory rule alone: the absolute cap is lifted unless a test sets it, and the machine's wired memory is not read"""
    monkeypatch.setitem(RI._REGISTRY, "mlx", None)
    monkeypatch.setattr(mlx_memory.KB, "wired_bytes", lambda: None)
    if "cap" not in request.node.name:
        monkeypatch.setattr(mlx_memory, "total_cap_bytes", lambda ram=None: 100000 * GIB)


def probe(fx, free_gib, chunk=8192, rows=1024):
    return mlx_memory.probe_chunk(chunk, int(free_gib * GIB), fx.run, fx, rows=rows)


def test_old_glm_profile_keeps_4096():
    """the profile the static rule was measured on (7.5 MiB per row, linear: 8192 rows peak +60 GiB): 73.7 GiB free still gives 4096"""
    fx = FakeMx(row=4.2 * MIB, persist=3.3 * MIB)
    c, need, ds = probe(fx, 73.7)
    assert c == 4096 and fx.calls == [1024, 2048]
    assert ds[1] == pytest.approx(2048 * 7.5 * MIB, rel=1e-6)


def test_lighter_prefill_unlocks_8192():
    """fused MLA / KDA prompt paths at ~5 MiB per row: 8192 rows need ~46 GiB, fits 73.7 - 8 GiB margin -> the full chunk"""
    fx = FakeMx(row=3 * MIB, persist=2 * MIB)
    c, need, _ = probe(fx, 73.7)
    assert c == 8192
    assert need == pytest.approx(8192 * 5 * MIB * mlx_meta.CHUNK_PROBE_SAFETY, rel=1e-6)
    assert mlx_meta.budget_chunk(8192, int(73.7 * GIB), row_bytes=ME.HEAVY_ROW_BYTES) == 4096     # what the static rule gave


def test_margin_and_safety_are_applied():
    """need(8192) = 8192 x 7 MiB x 1.15 = 64.4 GiB: 72 GiB free fails with the 8 GiB margin, passes without it; 63.2 GiB fails on the safety alone"""
    def run(free_gib, **kw):
        fx = FakeMx(row=7 * MIB)
        return mlx_memory.probe_chunk(8192, int(free_gib * GIB), fx.run, fx, rows=1024, **kw)[0]
    assert run(72) == 4096
    assert run(72, margin=0) == 8192
    assert run(63.2, margin=0) == 4096


def test_quadratic_transient_is_caught():
    """linear rows + a score tile growing with rows^2 (8192 rows: 8 + 64 GiB): fitted exactly, so 73.7 GiB free cuts to 4096 (a power law
    through the two points would say 62 GiB and keep 8192)"""
    fx = FakeMx(row=1 * MIB, quad=1024)                 # 1 KiB per row pair: 8192 rows -> 8 + 64 GiB
    c, need, ds = probe(fx, 73.7)
    assert c < 8192
    lin = ds[1] * 4 * mlx_meta.CHUNK_PROBE_SAFETY
    assert mlx_meta.probe_need(ds[0], ds[1], 1024, 8192) > lin
    assert need == int(((4096 * MIB) + 1024 * 4096 ** 2) * mlx_meta.CHUNK_PROBE_SAFETY)
    assert mlx_meta.probe_need(ds[0], ds[1], 1024, 8192) == int(72 * GIB * mlx_meta.CHUNK_PROBE_SAFETY)
    assert mlx_meta.probe_need(1 * GIB, 8 * GIB, 1024, 8192) == int(8 * GIB * 16 * mlx_meta.CHUNK_PROBE_SAFETY)   # d2 > 4 d1: pure quadratic through d2


def test_fixed_overhead_clamps_to_linear():
    """a fixed overhead makes d2 < 2 d1: linear through d2 (overestimate, safe side)"""
    d1, d2 = 2 * GIB, 3 * GIB
    assert mlx_meta.probe_need(d1, d2, 1024, 8192) == int(3 * GIB * 4 * mlx_meta.CHUNK_PROBE_SAFETY)


def test_noise_floor_is_linear():
    d1, d2 = 10 * MIB, 40 * MIB                         # ratio 4 but under the noise floor: linear
    assert mlx_meta.probe_need(d1, d2, 1024, 8192) == int(40 * MIB * 4 * mlx_meta.CHUNK_PROBE_SAFETY)


def test_single_baseline_counts_persistent_growth():
    """chunk-sized buffers kept after the first piece stay counted in the second piece's delta"""
    fx = FakeMx(row=0, persist=6 * MIB)
    _, _, ds = probe(fx, 200)
    assert ds == (1024 * 6 * MIB, 2048 * 6 * MIB)


def test_floor_and_no_free():
    fx = FakeMx(row=100 * MIB)
    assert probe(fx, 10)[0] == 512
    fx2 = FakeMx(row=1 * MIB)
    assert mlx_memory.probe_chunk(8192, None, fx2.run, fx2) == (8192, None, None) and fx2.calls == []


def test_cold_first_piece_does_not_cut_a_chunk_that_fits():
    """the first pass of a process peaks low (kernel compiles pace it): read cold, 1024/2048 rows look quadratic and cut 4096; a discarded
    warm-up piece keeps it"""
    class Cold(FakeMx):
        def run(self, n):
            self.calls.append(n)
            self.peak = max(self.peak, self.active + int(n * self.row * (0.6 if len(self.calls) == 1 else 1.0)))

    for warm, want, calls in ((0, 2048, [1024, 2048]), (512, 4096, [512, 1024, 2048])):
        fx = Cold(row=2 * MIB)
        got = mlx_memory.probe_chunk(8192, int(20 * GIB), fx.run, fx, rows=1024, warm_rows=warm)[0]
        assert got == want and fx.calls == calls


def test_probe_ids_spread_within_vocab():
    ids = mlx_meta.probe_ids({"text_config": {"vocab_size": 154880}}, 2048)
    assert len(ids) == 2048 and max(ids) < 154880 and len(set(ids)) == 2048
    with pytest.raises(ValueError, match="vocab_size"):
        mlx_meta.probe_ids({}, 8)                                 # never ids of a guessed vocabulary


@pytest.mark.parametrize("kw, free_gib, probed, want, asked", [
    # forced, explicit long-layout piece, light weights on a large machine
    (dict(forced=True, wide=True), 100, None, (512, None), []),
    (dict(long_layout=True, explicit="1024"), 100, None, (1024, 1024), []),
    (dict(wide=True), 100, 512, (2048, None), []),                       # the static rule keeps 2048: no probe
    (dict(chunk=8192), 30, 4096, (4096, None), [(8192, False)]),         # the static rule cuts: the probe answers
    (dict(chunk=8192), 30, None, (2048, None), [(8192, False)]),         # the probe fails: the static rule stays
    (dict(chunk=8192, cache_bytes=2 * GIB), 100, 8192, (8192, None), [(8192, True)]),          # small buffer cache: probed
    (dict(chunk=8192, long_layout=True), 30, 512, (8192, 8192), []),                           # long layout, cache fine: piece kept
    (dict(chunk=8192, long_layout=True, cache_bytes=2 * GIB), 100, 4096, (4096, 4096), [(8192, True)]),
])
def test_prefill_chunk_rule(kw, free_gib, probed, want, asked):
    """the load path runs the probe only where the static rule cuts or the cache is below the chunk working set; the static rule stays on failure"""
    seen = []

    def probe(piece, free, cache_bytes):
        seen.append((piece, cache_bytes is not None))
        if probed is None:
            raise RuntimeError("no probe")
        return probed, 0, (0, 0)

    args = dict(chunk=512, forced=False, explicit=None, long_layout=False, wide=False, cache_bytes=None)
    args.update(kw)
    got = startup.prefill_chunk(args.pop("chunk"), free=lambda: int(free_gib * GIB), row_bytes=lambda: ME.HEAVY_ROW_BYTES,
                                probe=probe, probe_rows=1024, log=lambda s: None, **args)
    assert got == want and seen == asked


def test_cache_limit_does_not_cap_chunk_on_derisked_profile():
    """DERISKED profile (1024 rows +1.48 GiB, 2048 +2.99 GiB, linear): cache 2 GiB is only a probe trigger, never a cap. Loaded weights
    197.3 GiB + the 204.8 GiB absolute ceiling leave 7.5 GiB for the transient: 4096 rows need 6.9 GiB (chosen), 8192 need 13.9 GiB (cut)."""
    row = int(1.48 * MIB)
    fx = FakeMx(weights=int(197.3 * GIB), row=row, persist=0)
    c, need, _ = mlx_memory.probe_chunk(8192, int(40 * GIB), fx.run, fx, rows=1024, total_cap=mlx_memory.total_cap_bytes(256 * GIB),
                                cache_bytes=int(2 * GIB))
    assert c == 4096
    assert need == int(4096 * row * mlx_meta.CHUNK_PROBE_SAFETY) and need is not None
    assert need <= mlx_memory.total_cap_bytes(256 * GIB) - int(197.3 * GIB)
    assert fx.calls == [1024, 2048]


def test_cache_cap_limit_never_picks_1024_on_derisked_profile():
    """the served 8K A/B showed 1024 slower than 8192: the 2 GiB cache must never cut the 2048/4096 point when free memory + ceiling allow it."""
    row = int(1.48 * MIB)
    fx = FakeMx(weights=int(197.3 * GIB), row=row, persist=0)
    c, _, _ = mlx_memory.probe_chunk(8192, int(40 * GIB), fx.run, fx, rows=1024, total_cap=mlx_memory.total_cap_bytes(256 * GIB),
                             cache_bytes=int(2 * GIB))
    assert c == 4096 and c >= 2048


def test_cache_limit_16gb_keeps_8192_when_ceiling_allows():
    """same DERISKED profile on a light baseline: need(8192) = 13.9 GiB fits free 40 - 8 = 32 GiB, so the full chunk stays."""
    row = int(1.48 * MIB)
    fx = FakeMx(row=row, persist=0)
    c, need, _ = mlx_memory.probe_chunk(8192, int(40 * GIB), fx.run, fx, rows=1024, cache_bytes=int(16 * GIB))
    assert c == 8192 and need == int(8192 * row * mlx_meta.CHUNK_PROBE_SAFETY)


def test_cache_limit_probe_without_free_memory():
    """cache_bytes alone is enough to probe (free_bytes None); without free memory or ceiling it keeps the chunk as asked; both None skips the probe."""
    fx = FakeMx(row=int(1.48 * MIB))
    c, _, _ = mlx_memory.probe_chunk(8192, None, fx.run, fx, rows=1024, cache_bytes=int(2 * GIB))
    assert c == 8192 and fx.calls == [1024, 2048]
    fx2 = FakeMx(row=int(1.48 * MIB))
    assert mlx_memory.probe_chunk(8192, None, fx2.run, fx2, cache_bytes=None) == (8192, None, None) and fx2.calls == []


def test_total_cap_keeps_heavy_weights_at_4096(monkeypatch):
    """GLM-5.3 on a 256 GB Mac: 175.3 GiB loaded, light prefill probe (8192 rows ~ +38 GiB) fits the 69.7 GiB free but 175.3 + 38 > the 204.8 GiB cap"""
    fx = FakeMx(weights=int(175.3 * GIB), row=3 * MIB, persist=1.2 * MIB)
    c, need, _ = mlx_memory.probe_chunk(8192, int(69.7 * GIB), fx.run, fx, rows=1024, total_cap=mlx_memory.total_cap_bytes(256 * GIB))
    assert mlx_memory.total_cap_bytes(256 * GIB) < 208 * GIB
    assert need < 69.7 * GIB - mlx_meta.CTX_MARGIN_BYTES and c == 4096


def test_total_cap_light_weights_unchanged(monkeypatch):
    fx = FakeMx(weights=100 * GIB, row=3 * MIB, persist=2 * MIB)
    assert mlx_memory.probe_chunk(8192, int(73.7 * GIB), fx.run, fx, rows=1024, total_cap=mlx_memory.total_cap_bytes(256 * GIB))[0] == 8192


def test_total_cap_derisked_after_load_drift_keeps_4096():
    """DS4.1 served on the 256 GB Mac: active 197.8 GiB (0.5 above the 197.3 of the first profile), probe +1.53/+3.06 GiB -> need(4096) 7.3 GiB:
    the 204.8 GiB ceiling flapped the chunk to 2048 (-20 % prefill); the chunk stays 4096 and 8192 stays cut"""
    fx = FakeMx(weights=int(197.8 * GIB), row=int(1.53 * MIB), persist=0)
    c, need, d = mlx_memory.probe_chunk(8192, int(32.6 * GIB), fx.run, fx, rows=1024, total_cap=mlx_memory.total_cap_bytes(256 * GIB), cache_bytes=int(2 * GIB))
    assert c == 4096 and need < mlx_memory.total_cap_bytes(256 * GIB) - int(197.8 * GIB)


@pytest.mark.parametrize("peak_2k", [3.5, 3.87])
def test_two_starts_that_read_one_peak_apart_pick_one_piece(peak_2k):
    """two starts of one server read 3.5 and 3.87 GiB for 2048 rows; with 16.3 GiB of room the 8192 piece must not depend on which one it was"""
    fx = FakeMx(row=int(peak_2k * GIB / 2048))
    assert mlx_memory.probe_chunk(8192, int(16.3 * GIB), fx.run, fx, rows=1024, margin=0)[0] == 4096


def test_the_spread_margin_does_not_halve_a_smaller_piece_that_fits():
    """3.81 GiB for 2048 rows, 9.5 GiB of room: 4096 rows need 8.8 GiB and fit as read"""
    fx = FakeMx(row=int(3.81 * GIB / 2048))
    assert mlx_memory.probe_chunk(8192, int(9.5 * GIB), fx.run, fx, rows=1024, margin=0)[0] == 4096


@pytest.mark.parametrize("chunk,writers,piece", [(8192, False, 8192), (8192, True, 4096), (4096, True, 4096), (1024, True, 1024)])
def test_the_long_piece_is_read_only_while_nobody_writes(chunk, writers, piece):
    from types import SimpleNamespace as NS
    from kyojin_core.server.mlx_batch import Wave
    assert Wave._piece(NS(_C=lambda: chunk, _pf_gate=NS(has_dec=writers))) == piece
