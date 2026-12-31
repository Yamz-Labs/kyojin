"""One session's decode row through be.gdn with its store put off (kda_triton.put_off) against the store at every step: the same bits for the outputs,
for every reader of the state, inside a device graph and after a prompt slice over kept rows."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("triton")
from kyojin_core.backends import kda_triton as kt  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec import kda_rec  # noqa: E402

D, NK, NV, DK, DV = 256, 4, 8, 64, 64


def _layer_full():
    g = torch.Generator("cuda").manual_seed(0)
    r = lambda *s, sc=1.0: (torch.randn(*s, device="cuda", generator=g) * sc).half()
    C = 2 * NK * DK + NV * DV
    w = dict(qkv=r(C, D, sc=D ** -.5), z=r(NV * DV, D, sc=D ** -.5), o=r(D, NV * DV, sc=(NV * DV) ** -.5), a=r(NV, D, sc=D ** -.5), b=r(NV, D, sc=D ** -.5),
             conv=r(C, 4, sc=.5), A_log=r(NV, sc=.5).float(), dt_bias=r(NV, sc=.5), norm=r(DV, sc=.1) + 1)
    if torch.version.hip:
        from kyojin_core.backends.torch_rocm import TorchRocmBackend
        be = TorchRocmBackend("cuda")
    else:
        be = TorchRef()                  # a CUDA card stores a state of this size at every step: the tests force put_off either way
    run = lambda x, st: be.gdn(x, n_k=NK, n_v=NV, dk=DK, dv=DV, conv_k=4, eps=1e-6, state=st, **w)
    return be, w, run, lambda T=1: r(T, D, sc=.5)


def _layer():
    _, _, run, rows = _layer_full()
    return run, rows


def _same(a, b):
    kda_rec.settle(a)
    return torch.equal(a["S"], b["S"]) and torch.equal(a["hist"], b["hist"])


def _pair(run, rows, monkeypatch, steps):
    """`steps` one-row steps on a lazy state and on a stored one, outputs compared"""
    lazy, ref = {}, {}
    for _ in range(steps):
        x = rows()
        monkeypatch.setattr(kt, "put_off", lambda Ss: True)
        got = run(x, lazy)
        monkeypatch.setattr(kt, "put_off", lambda Ss: False)
        assert torch.equal(got, run(x, ref))
    return lazy, ref


@pytest.mark.parametrize("steps", [2, 3, 4, 5, 9])
def test_the_lone_row_puts_its_store_off_with_the_same_bits(steps, monkeypatch):
    run, rows = _layer()
    lazy, ref = _pair(run, rows, monkeypatch, steps)
    assert int(lazy[kda_rec.COUNT][0]) == (steps - 1) % (kt.KEPT_ROWS + 1)      # the first step arms the state and stores it
    assert _same(lazy, ref) and int(lazy[kda_rec.COUNT][0]) == 0


@pytest.mark.parametrize("T", [3, 24])
def test_a_prompt_slice_reads_the_kept_rows(T, monkeypatch):
    run, rows = _layer()
    lazy, ref = _pair(run, rows, monkeypatch, 4)
    x = rows(T)
    assert torch.equal(run(x, lazy), run(x, ref)) and _same(lazy, ref)


def test_inside_a_device_graph(monkeypatch):
    run, rows = _layer()
    lazy, ref = _pair(run, rows, monkeypatch, 2)
    x = rows()
    monkeypatch.setattr(kt, "put_off", lambda Ss: True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run(x, lazy)
    monkeypatch.setattr(kt, "put_off", lambda Ss: False)
    for _ in range(9):
        x.copy_(rows())
        graph.replay()
        assert torch.equal(out, run(x, ref))
    assert _same(lazy, ref)


def test_seated_arena_state_stores_on_lone_steps_and_matches_reference(monkeypatch):
    """a seated gdn state taking lone steps while put_off is True must store S every step so the next arena step reads the same bits"""
    import types
    from kyojin_core.graph.arena import SlotArena

    be, w, run, rows = _layer_full()
    st, ref = {}, {}
    x0 = rows()
    assert torch.equal(run(x0, st), run(x0, ref))
    node = types.SimpleNamespace(state="g", block="gdn", params=dict(n_k=NK, n_v=NV, dk=DK, dv=DV, conv_k=4, gate_act="silu"), weights={}, ins=())
    ar = SlotArena(types.SimpleNamespace(nodes=[node]), 4, 256, "cuda")
    ar.fixed = {"g": ("hist", "S")}
    ex = types.SimpleNamespace(state={"g": st})
    assert ar.adopt(0, ex)
    assert kda_rec.live(st) is None
    for _ in range(2):
        x = rows()
        monkeypatch.setattr(kt, "put_off", lambda Ss: True)
        got = run(x, st)
        monkeypatch.setattr(kt, "put_off", lambda Ss: False)
        assert torch.equal(got, run(x, ref))
        assert kda_rec.COUNT not in st
    x = rows()
    slots = torch.tensor([ar.slot[0]], dtype=torch.int32, device="cuda")
    monkeypatch.setattr(kt, "put_off", lambda Ss: True)
    got = be.gdn_batch(x, n_k=NK, n_v=NV, dk=DK, dv=DV, conv_k=4, eps=1e-6, states=ar.states_for("g", slots), rows=1, **w)
    monkeypatch.setattr(kt, "put_off", lambda Ss: False)
    want = run(x, ref)
    assert got is not None and torch.equal(got, want)
    assert torch.equal(st["S"], ref["S"]) and torch.equal(st["hist"], ref["hist"])
