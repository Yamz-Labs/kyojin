"""SessionPool._row_groups: plain batched decode rows split into balanced groups of <= backend.decode_rows_fast (ROCm: 8), env override."""
import pytest

from kyojin_core.graph.sessions import SessionPool


class _Be:
    def __init__(self, m):
        self.decode_rows_fast = m


def _groups(n, m, monkeypatch):
    pool = SessionPool.__new__(SessionPool)
    pool.be = _Be(m)
    return pool._row_groups(list(range(n)))


@pytest.mark.parametrize("n,sizes", [(1, [1]), (8, [8]), (9, [5, 4]), (12, [6, 6]), (16, [8, 8]), (17, [6, 6, 5])])
def test_balanced_groups_of_at_most_8(n, sizes, monkeypatch):
    g = _groups(n, 8, monkeypatch)
    assert [len(x) for x in g] == sizes
    assert [s for x in g for s in x] == list(range(n))       # every row once, order kept


def test_backend_without_limit_is_one_group(monkeypatch):
    assert _groups(16, None, monkeypatch) == [tuple(range(16))]
    assert _groups(16, 0, monkeypatch) == [tuple(range(16))]


def test_rocm_backend_default_is_no_split():
    """the EXL3 MoE decode kernels take 16 rows (Qwen FN on Strix: 2 x 8 is 5-16 % slower): only the ink2 decode path sets 8"""
    pytest.importorskip("torch")
    from kyojin_core.backends.torch_rocm import TorchRocmBackend
    assert TorchRocmBackend.decode_rows_fast == 0
