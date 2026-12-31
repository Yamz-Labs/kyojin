"""The requested context does not fit next to the device-resident routed experts: BatchGraphEngine._warm moves experts to host memory (the backend's
spill_experts) by the measured shortfall and warms at the requested context, instead of cutting it. The expert move itself keeps every expert's bytes
and points the table at their new home. CPU only."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backend import BackendHooks
from tests.server.test_ctx_fit import _oom  # noqa: E402

SLOPE = 1000                                                            # toy KV bytes per context token


class _SpillBe(BackendHooks):
    can_spill_experts = True

    def __init__(self, cap):
        self.cap, self.calls = cap, []

    def spill_experts(self, n):
        got = min(int(n), self.cap)
        self.cap -= got
        self.calls.append((int(n), got))
        return got


def _engine(monkeypatch, cap, limit=16384, ctx=36864, spill=True):
    from kyojin_core.server import batch_engine
    from kyojin_core.server.batch_engine import BatchGraphEngine
    from tests.server.test_graph_engine import ToyPool
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    from kyojin_core.server import fit as _fit
    monkeypatch.setattr(_fit, "reserve_bytes", lambda: 0.0)
    be = _SpillBe(cap)

    class BudgetEngine(BatchGraphEngine):
        warms = []

        def warmup(self):
            self.warms.append(self.pool.max_ctx)
            if self.pool.max_ctx > limit + (0 if not spill else (cap - be.cap)) // SLOPE:
                raise _oom()
            super().warmup()
    pool = ToyPool()
    pool.max_ctx = ctx
    if spill:
        pool.be = be
    eng = BudgetEngine(pool, slots=1, ctx=ctx, log=lambda *a: None, warm_ids=[5, 6, 7])
    monkeypatch.setattr(batch_engine, "_alloc_bytes", lambda: 10 ** 6 + SLOPE * eng.pool.max_ctx)
    return eng, be


def test_spill_reaches_the_requested_context(monkeypatch):
    eng, be = _engine(monkeypatch, cap=10 ** 9)
    eng._warm()
    assert eng.warm_report is None and eng.ctx == eng.pool.max_ctx == 36864 and eng.warms[-1] == 36864
    assert be.calls[0][0] == SLOPE * (36864 - 16384)                    # the measured shortfall, nothing more (reserve 0, spec off)


def test_no_spill_backend_keeps_the_fit(monkeypatch):
    eng, _ = _engine(monkeypatch, cap=10 ** 9, spill=False)
    eng._warm()
    assert eng.warm_report["fit"] == 16384 and eng.ctx == 16384


def test_too_little_to_spill_ends_warmed_at_the_fit(monkeypatch):
    eng, be = _engine(monkeypatch, cap=SLOPE * 4096)                    # only 4K more context worth of experts on the device
    eng._warm()
    rep = eng.warm_report
    assert rep["fit"] is not None and rep["fit"] < 36864 and eng.ctx == rep["fit"] and eng.warms[-1] == eng.ctx
    assert be.cap == 0


def _entry(E=8, rows=4, stride=16, host=()):
    from kyojin_core.backends import foreign_quant_kernels as fq
    g = torch.Generator().manual_seed(0)
    m = {"E": E, "I": rows, "H": rows, "host_ids": list(host)}
    orig = {}
    for p in ("g", "u", "d"):
        full = torch.randint(0, 256, (E, rows * stride), dtype=torch.uint8, generator=g)
        orig[p] = full.clone()
        if host:
            dev = [e for e in range(E) if e not in host]
            m[p + "_buf"] = (full[dev].clone(), full[list(host)].clone())
        else:
            m[p + "_buf"] = full.view(E, rows, stride).clone()
        m[p + "_ptrs"] = torch.zeros(E, dtype=torch.int64)
        m[p + "_stride"] = stride
    return fq, m, orig


def _check(m, orig):
    E = m["E"]
    host = m["host_ids"]
    dev = [e for e in range(E) if e not in set(host)]
    for p in ("g", "u", "d"):
        dbuf, hbuf = m[p + "_buf"]
        exb = dbuf.shape[1] if dbuf.numel() else hbuf.shape[1]
        for j, e in enumerate(dev):
            assert torch.equal(dbuf[j], orig[p][e]) and int(m[p + "_ptrs"][e]) == dbuf.data_ptr() + j * exb
        for j, e in enumerate(host):
            assert torch.equal(hbuf[j], orig[p][e]) and int(m[p + "_ptrs"][e]) == hbuf.data_ptr() + j * exb


@pytest.mark.parametrize("host", [(), (1, 6)])
def test_spill_entry_moves_bytes_and_repoints(host):
    fq, m, orig = _entry(host=host)
    ptrs = m["g_ptrs"]
    freed = fq._spill_entry(m, 3)
    assert len(m["host_ids"]) == len(host) + 3 and set(host) <= set(m["host_ids"])
    assert freed == 3 * sum(4 * 16 for _ in ("g", "u", "d"))
    assert m["g_ptrs"] is ptrs                                          # same table tensor: captured graphs keep reading it
    _check(m, orig)
    left = 8 - len(host) - 3
    assert fq._spill_entry(m, 100) == left * 3 * 64                   # capped at what is still on the device
    assert len(m["host_ids"]) == 8 and fq._spill_entry(m, 1) == 0
    _check(m, orig)
