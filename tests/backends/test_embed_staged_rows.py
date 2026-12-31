"""A row table's embedding inside a captured step: graph_decode._prepare_embed stages every row of the step (decode 1, verify <= 8) under
(table, rows); TorchRef.embed reads them instead of gathering on the host (a host copy cannot run inside a CUDA graph capture)."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef


class _Rows:
    def __init__(self):
        self.calls = 0

    def rows(self, ids):
        self.calls += 1
        return torch.tensor([[float(i), -float(i)] for i in ids])


@pytest.mark.parametrize("n", [1, 3])
def test_staged_rows_of_the_step_are_read_once(n):
    be, tab = TorchRef("cpu"), _Rows()
    staged = torch.arange(2 * n, dtype=torch.float32).reshape(n, 2) + 100
    be._embed_staged_map = {(id(tab), n): staged}
    be._embed_staged_ready = {(id(tab), n)}
    ids = torch.arange(n)
    assert torch.equal(be.embed(ids, norm_eps=1e-6, table=tab), staged) and tab.calls == 0
    again = be.embed(ids, norm_eps=1e-6, table=tab)                     # the flag is spent: the next eager step gathers its own rows
    assert tab.calls == 1 and torch.equal(again, tab.rows(list(range(n))))


def test_unstaged_row_count_gathers():
    be, tab = TorchRef("cpu"), _Rows()
    be._embed_staged_map = {(id(tab), 1): torch.zeros(1, 2)}
    be._embed_staged_ready = {(id(tab), 1)}
    out = be.embed(torch.tensor([4, 5]), norm_eps=1e-6, table=tab)
    assert tab.calls == 1 and out.tolist() == [[4.0, -4.0], [5.0, -5.0]]


def test_cuda_backend_reads_the_rows_staged_on_it():
    """graph_decode stages on the executor's backend: CudaBackend.embed must gather on itself, not on its inner TorchRef"""
    from kyojin_core.backends.cuda.backend import CudaBackend
    be, tab = CudaBackend.__new__(CudaBackend), _Rows()
    be.dev, be.ref = torch.device("cpu"), TorchRef("cpu")
    staged = torch.full((2, 2), 7.0)
    be.__dict__["_embed_staged_map"] = {(id(tab), 2): staged}
    be.__dict__["_embed_staged_ready"] = {(id(tab), 2)}
    assert torch.equal(be.embed(torch.tensor([1, 2]), norm_eps=1e-6, table=tab), staged) and tab.calls == 0
