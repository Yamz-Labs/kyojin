"""engram_block.prepare_rows (the Hy4 engram rows staged into static buffers before a captured replay): reads the table through rows_dev (raw bytes
H2D + device decode: ~25 ms less host work per verify pass than the host fp8 decode + fp32 H2D) when the table has it; a table
without rows_dev keeps table.rows(ids).float(). Same values either way."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


class _Tbl:
    def __init__(self, dev_ok):
        self.calls = []
        if dev_ok:
            self.rows_dev = self._dev

    def rows(self, ids):
        self.calls.append("rows")
        return torch.from_numpy(np.asarray(ids, dtype=np.float32)[..., None] * np.ones(4, dtype=np.float32))

    def _dev(self, ids, dev):
        self.calls.append("rows_dev")
        return self.rows(ids).to(dev)


def _run(tbl):
    from kyojin_core.graph.engram_block import prepare_rows
    from kyojin_core.graph.ops import get_ops
    st = {}
    ids = np.arange(6, dtype=np.int64).reshape(2, 3)
    prepare_rows(get_ops("torch"), ids, np.ones((2, 1), dtype=np.float32), st, table=tbl, head_dim=4, dev=torch.device("cpu"))
    return st["_rows"].clone(), st["_rows_ready"]


def test_rows_dev_used_and_same_values():
    a, b = _Tbl(True), _Tbl(False)
    ra, ok = _run(a)
    rb, _ = _run(b)
    assert ok and a.calls[0] == "rows_dev" and b.calls == ["rows"] and torch.equal(ra, rb)

