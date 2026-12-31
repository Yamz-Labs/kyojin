"""CPU tests: the PLE n-gram prefill lookahead asks the row table for exactly the rows the next chunk's synchronous read asks for (same bytes key), for any chunking."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref_ple import TorchPleOps  # noqa: E402
from kyojin_core.engine.host_rows import HostRows  # noqa: E402
from kyojin_core.graph.ple_block import stage_round  # noqa: E402

KW = dict(ngram_size=3, heads_per_ngram=2, eos_token_id=1, layer_multipliers=torch.arange(1, 5), head_vocab_sizes=torch.full((4,), 1000),
          head_offsets=torch.arange(4) * 1000)


class _Tab:
    def __init__(self):
        self.reads, self.pf = [], []

    def read(self, r):
        self.reads.append(r.copy())
        return {"weight": np.zeros((len(r), 2), np.uint8)}

    def prefetch(self, r):
        self.pf.append(r.copy())


def _rows(tab, st):
    w = {"t": tab, "m": KW["layer_multipliers"], "s": KW["head_vocab_sizes"], "o": KW["head_offsets"]}
    node = SimpleNamespace(block="ple_ngram", state="p", params={k: KW[k] for k in ("ngram_size", "heads_per_ngram", "eos_token_id")},
                           weights={"table": "t", "layer_multipliers": "m", "head_vocab_sizes": "s", "head_offsets": "o"})
    return HostRows(SimpleNamespace(g=SimpleNamespace(nodes=[node]), w=w.get, state={"p": st}))


@pytest.mark.parametrize("cuts", [(100, 200), (7, 64, 301), (1, 2, 3, 50)])
def test_prefetch_ids_equal_read_ids(cuts):
    g = torch.Generator().manual_seed(3)
    tok = torch.randint(0, 500, (400,), generator=g)
    tok[[5, 120, 121, 250]] = 1                                     # eos inside the prompt: segment resets must match too
    tab, st = _Tab(), {}
    ahead = _rows(tab, st)
    bounds = [0, *cuts, 400]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        ahead.read_ahead(tok[lo:hi].tolist(), tok[hi:hi + 9].tolist())
        for s, t, ids in ahead.hash_ple(tok[lo:hi].tolist()):
            stage_round(TorchPleOps("cpu"), [[(s, t, ids)]])
    own, nxt = [tab.pf[i] for i in range(0, len(tab.pf), 2)], tab.pf[1::2]          # the last chunk has no next one
    assert len(own) == len(tab.reads) == len(bounds) - 1 == len(nxt) + 1
    for p, r in zip(own, tab.reads):
        assert p.dtype == r.dtype and np.array_equal(p, r)
    for p, r in zip(nxt, tab.reads[1:]):                            # the read-ahead of the next chunk: the first rows it will ask for
        m = min(len(p), len(r))
        assert m and np.array_equal(p[:m], r[:m])


def test_prefetch_noop_without_prefetch_table():
    class Dense:
        pass
    _rows(Dense(), {}).read_ahead(list(range(10)), [1, 2])
