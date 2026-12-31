"""The torch loader of EXL3 expert stacks (graph/exl3_experts.load_proj_slab -> weights/pack_bind.ExpertSets): the bulk reader gives the stored bytes, a
whole layer is read at once and the layers after it are read ahead, in the order they run."""
import numpy as np
import pytest

from kyojin_core.ref.exl3_k import exl3_tile_layout
from kyojin_core.weights import native_io as NIO
from kyojin_core.weights import pack_bind, read_ahead
from kyojin_core.weights.exl3_stack import read_ragged
from kyojin_core.weights.source import open_weights

st = pytest.importorskip("safetensors.numpy")

LAYERS, ROLES, EXPERTS = (0, 1, 2, 10), ("gate", "up", "down"), 3


def _pack(path, roles=ROLES):
    """experts of different widths (ragged) on layer 2, uniform elsewhere"""
    rng, d = np.random.default_rng(5), {}
    for L in LAYERS:
        for e in range(EXPERTS):
            kt = 2 + (e if L == 2 else 0)
            for r in roles:
                pre = f"layers.{L}.moe.experts.{e}.{r}"
                tr = rng.integers(-2 ** 15, 2 ** 15, (kt, 2, 64)).astype(np.int16)
                kin, nout, _ = exl3_tile_layout(tr.shape)
                d[pre + ".trellis"] = tr
                d[pre + ".suh"] = rng.standard_normal(kin).astype(np.float16)
                d[pre + ".svh"] = rng.standard_normal(nout).astype(np.float16)
    st.save_file(d, str(path / "model.safetensors"))


def _same(a: dict, b: dict):
    assert set(a) - {"proj"} == set(b) - {"proj"}
    for k in set(b) - {"proj"}:
        assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k


def _direct(ws, L, role):
    return read_ragged([ws.get(f"layers.{L}.moe.experts.{e}.{role}.weight") for e in range(EXPERTS)])      # the mapped views, no bulk reader


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("roles", [ROLES, ("up", "down")])
def test_a_set_holds_the_stored_bytes_of_every_projection(tmp_path, monkeypatch, native, roles):
    if not native:
        monkeypatch.setattr(NIO, "_NIO", [None, True])
    _pack(tmp_path, roles)
    ws = open_weights(str(tmp_path))
    sets = pack_bind.ExpertSets.of(ws)
    assert pack_bind.ExpertSets.of(ws) is sets
    for L in LAYERS:
        for r in roles:
            _same(sets.take(f"layers.{L}.moe.experts", r), _direct(ws, L, r))
        assert not sets.held                                           # nothing of a layer stays once its projections are handed out
    _same(sets.take("layers.1.moe.experts", roles[0]), _direct(ws, 1, roles[0]))      # asked again (a second stack of one layer): read again
    ws.close()
    assert "_expert_sets" not in ws.__dict__


def test_the_layers_that_run_next_are_read_ahead(tmp_path, monkeypatch):
    """numeric layer order (10 runs after 2, not after 1), each set read once"""
    _pack(tmp_path)
    monkeypatch.setattr(read_ahead, "reclaimable_bytes", lambda: None)
    seen, read = [], pack_bind.read_expert_set
    monkeypatch.setattr(pack_bind, "read_expert_set", lambda ws, pre, f: seen.append(pre) or read(ws, pre, f))
    ws = open_weights(str(tmp_path))
    sets = pack_bind.ExpertSets.of(ws)
    keys = [f"layers.{L}.moe.experts" for L in LAYERS]
    for i, key in enumerate(keys):
        for r in ROLES:
            sets.take(key, r)
        assert list(sets.ahead.fut) == keys[i + 1:i + 3]
    ws.close()
    assert seen == keys


def test_load_proj_slab_uploads_the_stored_bytes(tmp_path):
    torch = pytest.importorskip("torch")
    from kyojin_core.add.wire import _RawExpertStack
    from kyojin_core.graph.exl3_experts import load_proj_slab

    _pack(tmp_path)
    ws = open_weights(str(tmp_path))
    for L in (0, 2):
        for r in ROLES:
            mat = _RawExpertStack(ws, f"layers.{L}", f"{r}.weight", EXPERTS)
            (words, su, sv), (tr, _, _) = load_proj_slab(mat, EXPERTS, "cpu")
            want = _direct(ws, L, r)
            assert np.array_equal(words.numpy(), want["buf"].view(np.int16))
            for e in range(EXPERTS):
                stored = ws.get(f"layers.{L}.moe.experts.{e}.{r}.weight").parts
                for name, got in (("trellis", tr[e]), ("suh", su[e]), ("svh", sv[e])):
                    assert got.numpy().tobytes() == stored[name].view().tobytes(), (L, r, e, name)
    assert "_expert_sets" in ws.__dict__
    ws.close()
