# SPDX-License-Identifier: MIT
"""Draft-side host syncs (zero-bubble round): a block head's draft_conf reads the device ONCE, whatever its token chain (selector / markov:
the chain step that picks the next token stays on the device). Every extra read is a stall between draft and verify."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tests.spec import block_pack as BP  # noqa: E402
from tests.spec.test_torch_block_drafter import _ctx, _head  # noqa: E402

READS = ("tolist", "numpy", "item", "__int__", "__float__", "__bool__", "__index__")


def count_reads(monkeypatch):
    reads = []
    for name in READS:
        orig = getattr(torch.Tensor, name)
        monkeypatch.setattr(torch.Tensor, name, (lambda o, nm: lambda self, *a: (reads.append(nm), o(self, *a))[1])(orig, name))
    return reads


@pytest.mark.parametrize("name", list(BP.SCENARIOS))
def test_block_draft_conf_is_one_host_read(tmp_path, monkeypatch, name):
    h = _head(tmp_path, name)
    assert h.kind in ("selector", "markov")
    st = h.new_state()
    h.observe(st, _ctx(np.random.default_rng(1).standard_normal((9, 2 * BP.D)).astype(np.float32)), 0)
    ref = h.draft_conf(st, 4, 9, h.max_draft)
    reads = count_reads(monkeypatch)
    toks, ps = h.draft_conf(st, 4, 9, h.max_draft)
    assert reads == (["numpy"] if h.kind == "selector" else ["tolist"]), reads      # the selector's edges, or the chain's rows
    monkeypatch.undo()
    assert (toks, ps) == ref and len(toks) == h.max_draft and all(0.0 < p <= 1.0 for p in ps)
    short_toks, short_ps = h.draft_conf(st, 4, 9, 2)                           # a shorter chain = the first steps of the long one
    assert short_toks == toks[:2]
    # the head's product reads 2 rows here, max_draft above: a CPU BLAS may round the two shapes differently in fp32
    assert short_ps == pytest.approx(ps[:2], abs=1e-6)
