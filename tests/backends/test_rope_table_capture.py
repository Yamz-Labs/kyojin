"""Rope position tables vs captured CUDA graphs (Q27 RTX at 244K: graph-mode steps read the 128K cos / sin table that a long prefill had
reallocated -> garbage / NaN logits, eager right).
- reserve_positions / ensure_positions size the tables from the HOST-known positions before a step (eager or captured; a T = 1 rope never
  syncs to grow its table), growing by doubling (no realloc per token);
- every captured-graph key (GraphDecode / batch / mix via _state_caps, GraphFn via its key) carries each table's (rows, pointer): a table
  regrown anyway recaptures instead of replaying a stale pointer."""
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from kyojin_core.backends.cuda import glue_triton as GT  # noqa: E402
from kyojin_core.backends.cuda import graph_decode as GD  # noqa: E402

CPU = torch.device("cpu")


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(GT, "_CS", {})
    monkeypatch.setattr(GT, "_FLOOR", [1 << 10])
    return GT


def ref(dims, base, n):
    th = torch.arange(n).double()[:, None] * (base ** (-2.0 * torch.arange(dims // 2, dtype=torch.float64) / dims))[None, :]
    return torch.cat([th.cos().float(), th.sin().float()], 1)


def test_reserve_grows_existing_tables_and_floors_new_ones(fresh):
    t0 = GT.rope_table(8, 10000.0, 10, CPU)
    assert t0.shape[0] == 1 << 10
    GT.reserve_positions(5000)
    t1 = GT._CS[(8, 10000.0, "cpu")]
    assert t1.shape[0] >= 5000
    assert torch.equal(t1[:5000], ref(8, 10000.0, 5000))
    assert GT.rope_table(16, 1e6, 3, CPU).shape[0] >= 5000        # a table created after the reserve
    assert GT.rope_table(8, 10000.0, 4999, CPU) is t1              # covered: no realloc (a captured pointer stays valid)
    GT.reserve_positions(100)                                     # a smaller reserve never shrinks
    assert GT._CS[(8, 10000.0, "cpu")] is t1


def test_step_by_step_positions_past_the_table_do_not_realloc_per_token(fresh):
    GT.rope_table(8, 10000.0, 10, CPU)
    ptrs = set()
    for p in range(1000, 1400):                                   # an eager T = 1 decode crossing the 1024-row table
        GD.ensure_positions(p + 1)
        t = GT._CS[(8, 10000.0, "cpu")]
        assert t.shape[0] >= p + 1
        ptrs.add(t.data_ptr())
    assert len(ptrs) == 2                                         # the table before + ONE doubling


def test_graph_keys_change_when_a_table_regrows(fresh):
    states = {"a": {"kk": torch.zeros(1, 64, 2), "n": 0}}
    GT.rope_table(8, 10000.0, 10, CPU)
    k0 = GD._state_caps(states)
    fn = GD.GraphFn(lambda: None, key_fn=lambda: "head")
    f0 = fn.key_fn()
    assert k0 == GD._state_caps(states) and f0 == fn.key_fn()
    GT.rope_table(8, 10000.0, 3000, CPU)                          # a long prefill past the table
    assert GD._state_caps(states) != k0                           # GraphDecode / batch / mix keys
    assert fn.key_fn() != f0                                      # GraphFn (draft-head graphs) too


def test_executor_reserve_raises_the_position_floor(fresh):
    GD.reserve(types.SimpleNamespace(state={}), 300000)
    assert GT._FLOOR[0] == 300000
    assert GT.rope_table(8, 10000.0, 1, CPU).shape[0] >= 300000





@pytest.mark.skipif(not torch.cuda.is_available(), reason="the triton rope kernel")
def test_eager_t1_rope_past_the_table_equals_a_table_sized_up_front(fresh):
    """T = 1 steps at positions crossing the table end (prompt below it): with ensure_positions, the rope output == the one with the
    table sized up front (the table rows are computed the same way, so the outputs are bitwise equal)"""
    dev = torch.device("cuda")
    H, hd, dims = 2, 64, 32
    x = torch.randn(1, H * hd, device=dev)
    GT.rope_table(dims, 10000.0, 10, dev)                         # the default (floored) 1024-row table
    ps = (1020, 1023, 1024, 1500, 3000)
    got = []
    for p in ps:
        GD.ensure_positions(p + 1)
        got.append(GT.rope_neox_first(x, torch.tensor([p], device=dev), dims, 10000.0, hd))
    GT._CS.clear()
    GT.reserve_positions(8192)
    for g, p in zip(got, ps):
        assert torch.equal(g, GT.rope_neox_first(x, torch.tensor([p], device=dev), dims, 10000.0, hd)), p
