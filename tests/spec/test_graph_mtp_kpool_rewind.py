"""MtpDrafter prefix hit below the head's committed length on a kpool / QSA layer: rewind to the pooled-block boundary and recommit from the kept taps
(KpoolStatic / QsaStatic.rewind(keep = cached) has no row history, it used to refuse -> a full re-prefill)."""
from types import SimpleNamespace

import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.spec.heads.paired_mtp import MtpDrafter
from kyojin_core.spec.heads.mtp_gqa import pooled_block_rows

D, B = 4, 8


def _drafter(kind, mv=40, keep_from=0):
    d = MtpDrafter.__new__(MtpDrafter)
    kv = {"k": torch.zeros(64, D), "n": mv}
    if kind == "kpool":
        ix = {"pk": torch.zeros(8, 2), "gt_buf": torch.zeros(B, 2), "ik_buf": torch.zeros(B, 2), "n": mv}
    else:
        ix = {"blk_k": torch.zeros(8, 2), "tail_k": torch.zeros(B, 2), "n": mv}
    d.ex = SimpleNamespace(state={"kv": kv, "ix": ix})
    d.D, d.depth, d.ext, d.stats = D, 2, 0, {"rows": 0}
    d.ids, d.mv, d.pend = list(range(100)), mv, []
    d.state = SimpleNamespace(n_ctx=mv)
    d._marks = {}
    d._taps, d._nt = [(keep_from, torch.arange(mv - keep_from, dtype=torch.float32).reshape(-1, 1).repeat(1, D))], mv
    d.calls = []

    def rows(toks, h, pos0):
        d.calls.append((list(toks), int(h.shape[0]), pos0))
        d.ex.state["kv"]["n"] = pos0 + len(toks)
        d.ex.state["ix"]["n"] = pos0 + len(toks)
    d._mtp_rows = d._mtp_fill = rows
    return d


@pytest.mark.parametrize("kind", ["kpool", "qsa"])
def test_hit_below_mv_rewinds_to_boundary_and_recommits(kind):
    d = _drafter(kind)
    ids = list(range(100))
    cached = 21                                              # block boundary 16
    assert d.reuse_refusal(ids, cached) is None
    assert d.reuse_prefix(ids, cached)
    assert d.calls == [(list(range(16, 21)), 5, 16)]         # pairs 16 .. 20 recommitted from taps h_15 .. h_19
    assert d.ex.state["kv"]["n"] == 21 and d.ex.state["ix"]["n"] == 21 and d.mv == 21


def test_exact_boundary_recommits_nothing():
    d = _drafter("kpool")
    assert d.reuse_prefix(list(range(100)), 24)
    assert d.calls == [] and d.ex.state["ix"]["n"] == 24 and d.ex.state["kv"]["n"] == 24


def test_refuses_when_taps_of_the_block_are_gone():
    d = _drafter("kpool", keep_from=18)                      # taps start at 18: rows 15..17 of the block are missing
    why = d.reuse_refusal(list(range(100)), 21)
    assert why is not None and "taps" in why
    assert not d.reuse_prefix(list(range(100)), 21)


def test_no_indexer_state_unchanged():
    d = _drafter("kpool")
    d.ex.state.pop("ix")
    assert pooled_block_rows(d.ex.state) == 0
    assert d.reuse_refusal(list(range(100)), 21) is None
