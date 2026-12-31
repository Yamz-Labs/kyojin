"""Arena + speculation: a packed (--k-bits) KV stays the session's own store (the arena holds its 4 addresses, so it never takes more than fp16 KV),
and a drafter without a head arena leaves the target's plain rounds on the arena. CPU (the kernels are replaced; the addresses are checked)."""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.graph.arena import SlotArena  # noqa: E402
from kyojin_core.kv import qc_static as QC  # noqa: E402

PLANES = ("kk", "sk", "vv", "sv")


def _packed(cap, g=8, bits=8):
    st = {k: torch.zeros(1, cap, g * bits, dtype=torch.int32) for k in ("kk", "vv")}
    st.update({k: torch.zeros(1, cap, g, dtype=torch.half) for k in ("sk", "sv")})
    st.update(_kvfmt=(bits, bits), _kvx=("sk", "sv"), _kvpage=QC.PAGE, n=cap)
    return st


def _fp16(cap, g=8):
    return {"kk": torch.zeros(8, cap, 32 * g // 8, dtype=torch.half), "vv": torch.zeros(8, cap, 32 * g // 8, dtype=torch.half), "n": cap}


def _arena(layers, slots=6, ctx=131072):
    nodes = [types.SimpleNamespace(state=f"a{i}", block="attn_gqa") for i in range(layers)]
    return SlotArena(types.SimpleNamespace(nodes=nodes), slots, ctx, "cpu")


def _bytes(states):
    return sum(t.numel() * t.element_size() for st in states for t in st.values() if torch.is_tensor(t))


def _total(make, layers=12, sessions=6):
    ar = _arena(layers)
    exs = [types.SimpleNamespace(state={f"a{i}": make(QC.PAGE) for i in range(layers)}) for _ in range(sessions)]
    for sid, ex in enumerate(exs):
        assert ar.adopt(sid, ex), ar.off_why
    ar.sync(exs, [ar.slot[s] for s in range(sessions)])                      # what the driver does before a launch
    return ar, exs, sum(ar.nbytes().values()) + _bytes([st for ex in exs for st in ex.state.values()])


def _resolves(ar, name, slot, st):
    t = ar.t[name]
    return [t[k].data_ptr() + int(off) * t[k].element_size() for k, off in zip(PLANES, t["tab"][slot])] == [st[k].data_ptr() for k in PLANES]


def test_packed_kv_takes_no_more_than_fp16_and_grows_with_the_sessions():
    ar, exs, packed = _total(_packed)
    assert packed < _total(_fp16)[2]
    st = exs[0].state["a0"]
    assert st["kk"].shape[1] == QC.PAGE                                      # not rebound to a full-context slab
    for sid, ex in enumerate(exs):
        assert ar.ready(sid, ex) and all(_resolves(ar, n, ar.slot[sid], s) for n, s in ex.state.items())
    assert _resolves(ar, "a0", ar.dummy, ar.t["a0"])                          # padding rows write to the shared pads
    assert ar.t["a0"]["kk"] is ar.t["a11"]["kk"]


def test_a_grown_packed_store_is_readdressed():
    ar, exs, _ = _total(_packed, layers=2, sessions=2)
    st = exs[1].state["a1"]
    st.update({k: v for k, v in _packed(4 * QC.PAGE).items() if k in PLANES})
    ar.sync(exs, [ar.slot[0], ar.slot[1]])
    assert _resolves(ar, "a1", ar.slot[1], st) and ar.ready(1, exs[1])
    assert ar.states_for("a1", torch.tensor([0, 1])).bt_all.shape == (ar.S + 1, QC.page_cap(131072 + 16) // QC.PAGE)


def test_packed_step_reaches_each_row_through_its_slot(monkeypatch):
    ar, exs, _ = _total(_packed, layers=1, sessions=3)
    seen = {}

    def launch(q, k_new, v_new, pos, stores, bt, fmt, *a, sess=None):
        seen.update(stores=stores, sess=sess, bt=bt, fmt=fmt)

    monkeypatch.setattr(QC, "_attend_batch", launch)
    slots = torch.tensor([ar.slot[2], ar.slot[0]])
    QC.attend_arena(ar.states_for("a0", slots), None, None, None, None, n_head=8, n_kv=8, head_dim=32)
    for row, sid in enumerate((2, 0)):
        got = [s.t.data_ptr() + int(off) * s.t.element_size() for s, off in zip(seen["stores"], seen["sess"][row])]
        assert got == [exs[sid].state["a0"][k].data_ptr() for k in PLANES]
    assert seen["fmt"] == (8, 8) and seen["bt"].shape[0] == 2 and seen["bt"][1, :3].tolist() == [0, 1, 2]


@pytest.mark.parametrize("head", ["indexer", "packed"])
def test_a_head_without_a_head_arena_leaves_plain_rounds_on_the_arena(monkeypatch, head):
    from tests.graph.test_arena_head_refusal import _fake
    eng, pool, dec = _fake(monkeypatch, 8.0)
    m = types.SimpleNamespace(nkv=2, hd=64, mrope=False, kind=head, kv_packed=lambda dev: head == "packed",
                              _slot=("a", "b") if head == "indexer" else ("a",))
    for sl in dec:
        sl.dr = types.SimpleNamespace(m=m)
    touched = []
    pool.arena_get = lambda sids: touched.append(sids)
    pool.arena_rows = None
    pool.__dict__["_arena"] = None
    assert eng._arena_bs(dec, [1, 2], 4, 3) is None
    assert "head" in eng._abad.lower() and eng.stats["arena_spec_off"] == eng._abad
    assert not pool.__dict__.get("arena_plain_off")
    assert not touched and pool.arena_rows is None                            # decided before any session is adopted or re-armed


def test_a_packed_layer_read_through_selected_keys_is_not_pooled():
    ar = _arena(1)
    ar.selected = {"a0"}
    assert not ar.adopt(0, types.SimpleNamespace(state={"a0": _packed(QC.PAGE)}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA / ROCm device")
def test_gpu_packed_arena_parity_with_growth_and_slot_churn():
    """Real GPU parity (CUDA & ROCm): packed KV (--k-bits 8) through SlotArena address rows matches per-session QC.attend
    across store growth and session churn (evict + adopt new session into the same slot)."""
    dev = torch.device("cuda")
    nh, nkv, hd, bits = 8, 2, 128, 8
    g = torch.Generator(device=dev).manual_seed(42)

    def make_pair(cap, prefill_n):
        st_a, st_r = {}, {}
        QC.alloc(st_a, cap, nkv, hd, bits, bits, dev)
        QC.alloc(st_r, cap, nkv, hd, bits, bits, dev)
        kp = torch.randn(prefill_n, nkv * hd, device=dev, generator=g, dtype=torch.float16)
        vp = torch.randn(prefill_n, nkv * hd, device=dev, generator=g, dtype=torch.float16)
        QC.write(st_a, kp, vp, 0, n_kv=nkv, head_dim=hd)
        QC.write(st_r, kp, vp, 0, n_kv=nkv, head_dim=hd)
        st_a["n"] = st_r["n"] = prefill_n
        return types.SimpleNamespace(state={"a0": st_a}), st_r

    nodes = [types.SimpleNamespace(state="a0", block="attn_gqa")]
    ar = SlotArena(types.SimpleNamespace(nodes=nodes), 3, 2048, dev)
    ex0, ref0 = make_pair(QC.PAGE, 40)
    ex1, ref1 = make_pair(QC.PAGE, 60)
    ex2, ref2 = make_pair(QC.PAGE, 120)
    for sid, ex in ((0, ex0), (1, ex1), (2, ex2)):
        assert ar.adopt(sid, ex), ar.off_why

    # Grow session 1's store in place (re-allocate to 4 pages, copy existing rows) before syncing
    old1 = ex1.state["a0"]
    grown1 = {}
    QC.alloc(grown1, 4 * QC.PAGE, nkv, hd, bits, bits, dev)
    for k in PLANES:
        grown1[k][:, : old1[k].shape[1]] = old1[k]
    grown1["n"] = old1["n"]
    ex1.state["a0"] = grown1

    # Churn slot: release session 0 and adopt a brand-new session 3 into the freed slot
    freed_slot = ar.slot[0]
    ar.release(0)
    ex3, ref3 = make_pair(2 * QC.PAGE, 90)
    assert ar.adopt(3, ex3), ar.off_why
    assert ar.slot[3] == freed_slot

    active = [(3, ex3, ref3), (1, ex1, ref1), (2, ex2, ref2)]
    exs = [x[1] for x in active]
    slots_list = [ar.slot[x[0]] for x in active]
    ar.sync(exs, slots_list)

    B = len(active)
    q = torch.randn(B, nh * hd, device=dev, generator=g, dtype=torch.float16)
    kn = torch.randn(B, nkv * hd, device=dev, generator=g, dtype=torch.float16)
    vn = torch.randn(B, nkv * hd, device=dev, generator=g, dtype=torch.float16)
    pos = torch.tensor([x[2]["n"] for x in active], device=dev, dtype=torch.int32)
    slots = torch.tensor(slots_list, device=dev, dtype=torch.int32)

    got = QC.attend_arena(ar.states_for("a0", slots), q, kn, vn, pos, n_head=nh, n_kv=nkv, head_dim=hd)
    refs = torch.cat([
        QC.attend(ref, q[i:i + 1], kn[i:i + 1], vn[i:i + 1], int(pos[i].item()), n_head=nh, n_kv=nkv, head_dim=hd)
        for i, (_, _, ref) in enumerate(active)
    ], dim=0)
    rel_err = float((got - refs).norm() / refs.norm())
    assert rel_err <= 2e-3, f"GPU packed arena parity drift: {rel_err:.3e}"
