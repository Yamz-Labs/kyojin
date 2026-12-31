"""BatchGraphDecode used to capture the whole N-session step without staging the engram / PLE rows (only GraphDecode did): TorchRef.engram then took its host path inside the
capture ('Cannot copy between CPU and CUDA tensors during CUDA graph capture unless the CPU tensor is pinned') and every batched step on ROCm (Hy4 --slots 4) ran eager.
_RowStage stages each session's slice of the step tokens through the same GraphDecode methods. CPU stub: no GPU, the staging functions are recorded."""
import types

import pytest

torch = pytest.importorskip("torch")

gd = pytest.importorskip("kyojin_core.backends.cuda.graph_decode")
from kyojin_core.graph import engram_block  # noqa: E402
from kyojin_core.engine import host_rows  # noqa: E402


def node(block, state):
    return types.SimpleNamespace(block=block, state=state, params={"ngram": 2, "heads": 1, "mult": 1, "primes": [3], "offs": [0], "token_map": None, "pad_id": 0, "head_dim": 4},
                                 weights={"table": "t"})


def fake_ex(blocks):
    g = types.SimpleNamespace(nodes=[node(b, "s") for b in blocks])
    ex = types.SimpleNamespace(g=g, state={"s": {}})
    ex.w = lambda name: types.SimpleNamespace()
    return ex


def test_stage_inactive_without_engram_or_ple_nodes():
    assert not gd._RowStage(fake_ex(["linear", "moe"]), 1, "cpu").active


def test_stage_active_and_stages_only_its_own_rows(monkeypatch):
    seen = []
    monkeypatch.setattr(host_rows, "engram_compute_ids", lambda tok, st, **kw: (seen.append(list(tok)) or (tok, tok)))
    monkeypatch.setattr(engram_block, "prepare_rows", lambda o, ids, valid, st, **kw: st.__setitem__("_rows_ready", True))
    ex = fake_ex(["engram"])
    st = gd._RowStage(ex, 2, "cpu")
    assert st.active
    st._prepare_engram([7, 8, 9, 10][2:4])                  # the second session's slice of a 2-session, 2-row step
    assert seen == [[9, 10]] and ex.state["s"]["_rows_ready"] is True
    st._clear_staged_flags()
    assert ex.state["s"]["_rows_ready"] is False
