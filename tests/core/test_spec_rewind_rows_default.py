"""The one rewind (spec/batch_runner.rewind_rows) of a multi-row pass must tell the state kinds its row count in eager mode too. The multi-row k-pool / KDA / QSA kernels
record the per-row staging of rows 0..T-2 only (the last row's state is the live buffer), so KpoolStatic.rewind(keep == T) without a row count
copied record T-1: a stale one left by an earlier, wider pass. The staging of the open k-block was corrupted and the logits blew up once that
block completed (glm eager chained snap / 2-row pass / rewind: round 3 max|dlogit| 9-12 vs graph 0.01-0.36)."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec.batch_runner import rewind_rows  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402


def _kpool_after_pass(T, wide=4, k=4, d=8):
    """a KpoolStatic slot right after an eager T-row pass that followed a wider (`wide`-row) one"""
    g = torch.Generator().manual_seed(0)
    st = {"gt_buf": torch.randn(k, d, generator=g), "ik_buf": torch.randn(k, d, generator=g), "pk": torch.zeros(16, d), "n": 100}
    assert SI.arm_states({"idx": st}, wide) == 1
    st["_grec"].copy_(torch.randn(wide, k, d, generator=g))               # the wider pass's records (rows 0..wide-2) + garbage
    st["_irec"].copy_(torch.randn(wide, k, d, generator=g))
    s0 = SI.snapshot_states({"idx": st})
    for t in range(T):                                                    # the T-row pass: rows 0..T-2 recorded, row T-1 = live buffers
        st["gt_buf"].add_(1.0)
        st["ik_buf"].add_(1.0)
        if t < T - 1:
            st["_grec"][t].copy_(st["gt_buf"])
            st["_irec"][t].copy_(st["ik_buf"])
    st["n"] = 100 + T
    return st, s0


@pytest.mark.parametrize("T", [2, 3])
def test_eager_rewind_keep_all_rows_keeps_the_live_staging(T):
    st, s0 = _kpool_after_pass(T)
    live_g, live_i = st["gt_buf"].clone(), st["ik_buf"].clone()
    assert rewind_rows({"idx": st}, s0, T, T) == (False, None)
    assert st["n"] == 100 + T
    assert torch.equal(st["gt_buf"], live_g) and torch.equal(st["ik_buf"], live_i)   # trunk: record T-1 (stale) copied in


def test_eager_rewind_partial_keep_uses_the_record():
    T = 3
    st, s0 = _kpool_after_pass(T)
    want = st["_grec"][0].clone()
    assert rewind_rows({"idx": st}, s0, 1, T) == (False, None)
    assert st["n"] == 101 and torch.equal(st["gt_buf"], want)
