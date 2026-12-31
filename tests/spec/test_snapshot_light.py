"""Light snapshots of the verify round (graph-mode GraphSpec): no device clones, and every rewind with keep >= 1 lands on the same state as
with the full snapshot; keep <= 0 on a light snapshot refuses (never a silent reset)."""
import copy

import numpy as np
import pytest
pytest.importorskip("torch")                                       # the torch-less venv skips this module, it does not error
import torch

from kyojin_core.spec import state_iface as SI


def _states():
    g = torch.Generator().manual_seed(5)
    r = lambda *s: torch.randn(*s, generator=g)                                   # noqa: E731
    return {
        "kda": (SI.KdaRecurrent(), {"hist": r(3, 8), "S": r(2, 4, 4)}),
        "kpool": (SI.KpoolStatic(), {"gt_buf": r(4, 8), "ik_buf": r(4, 8), "pk": r(16, 8), "n": 10}),
        "qsa": (SI.QsaStatic(), {"tail_k": r(4, 8), "blk_k": r(16, 8), "n": 10}),
        "ple": (SI.PleStatic(), {"conv": r(3, 8), "_packed": True, "toks": np.array([7, 8, 9]), "ntok": 3}),
    }


def _verify_pass(kind, st, rows):
    """what a verify pass of `rows` rows leaves: the live buffers moved on, per-row records written, n advanced"""
    kind.arm(st, rows)
    g = torch.Generator().manual_seed(11)
    for k in [k for k in st if k.endswith("rec") and k.startswith("_")]:
        st[k].copy_(torch.randn(st[k].shape, generator=g))
    for k in ("hist", "S", "gt_buf", "ik_buf", "tail_k", "conv"):
        if k in st:
            st[k].add_(1.0)
    if "n" in st:
        st["n"] += rows
    if "toks" in st:
        st["toks"], st["ntok"] = np.concatenate([st["toks"], np.arange(100, 100 + rows)]), st["ntok"] + rows


def _eq(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if torch.is_tensor(a[k]):
            assert torch.equal(a[k], b[k]), k
        elif isinstance(a[k], np.ndarray):
            assert np.array_equal(a[k], b[k]), k
        else:
            assert np.array_equal(a[k], b[k]), k


@pytest.mark.parametrize("name", ["kda", "kpool", "qsa", "ple"])
@pytest.mark.parametrize("rows", [2, 4])
def test_light_rewind_equals_full(name, rows):
    for keep in range(1, rows + 1):
        kind, st = _states()[name]
        full, light = kind.snapshot(st), kind.snapshot_light(st)
        assert light["_light"] and not any(torch.is_tensor(v) and v.numel() > 3 for v in light.values())   # no device buffer copied
        _verify_pass(kind, st, rows)
        a, b = copy.deepcopy(st), copy.deepcopy(st)
        assert kind.rewind_rows(a, full, keep, rows) and kind.rewind_rows(b, light, keep, rows)
        _eq(a, b)
        a, b = copy.deepcopy(st), copy.deepcopy(st)
        assert kind.rewind(a, full, keep) and kind.rewind(b, light, keep)
        _eq(a, b)


@pytest.mark.parametrize("name", ["kda", "kpool", "qsa", "ple"])
def test_light_snapshot_never_restores(name):
    kind, st = _states()[name]
    full, light = kind.snapshot(st), kind.snapshot_light(st)
    before = copy.deepcopy(st)
    _verify_pass(kind, st, 3)
    after = copy.deepcopy(st)
    assert kind.rewind(st, light, 0) is False                                    # refused, untouched
    _eq(st, after)
    assert kind.rewind(st, full, 0) is True                                      # the full snapshot restores
    for k in ("hist", "S", "gt_buf", "ik_buf", "tail_k", "conv"):
        if k in before:
            assert torch.equal(st[k], before[k])


def test_snapshot_states_light_and_graph_spec_choice(monkeypatch):
    from kyojin_core.spec.graph_spec import GraphSpec
    sts = {n: st for n, (_, st) in _states().items()}
    sts["kv"] = {"kk": torch.zeros(1, 4, 2), "vv": torch.zeros(1, 4, 2), "n": 3}
    full, light = SI.snapshot_states(sts), SI.snapshot_states(sts, light=True)
    assert torch.is_tensor(full["kda"]["S"]) and light["kda"] == {"_light": True}
    assert light["kpool"] == {"n": 10, "_light": True} and light["kv"] == full["kv"]
    gs = object.__new__(GraphSpec)
    gs.ex = type("Ex", (), {"state": sts})()
    gs.graph = True
    assert gs.in_place and gs.solo_verifier(0).light and gs.solo_verifier(0).replay is None
    gs.graph = False                                                             # eager mode may restore + replay: full snapshots
    assert not gs.in_place and not gs.solo_verifier(0).light and gs.solo_verifier(0).replay is not None
