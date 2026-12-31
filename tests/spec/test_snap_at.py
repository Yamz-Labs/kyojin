"""snapshot_prefix(at=): a slot snapshotted from the state its ops tapped at a position inside the prefill forward (st["_at"][at], consumed once)."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec import state_iface as si  # noqa: E402


def _state(dev, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"S": torch.randn(2, 4, 8, 8, generator=g).to(dev), "hist": torch.randn(2, 3, generator=g).to(dev)}


def test_tapped_slot_snapshots_the_tap_and_consumes_it():
    st, tap = _state("cpu", 0), _state("cpu", 1)
    live = {k: v.clone() for k, v in st.items()}
    st["_at"] = {100: tap, 90: _state("cpu", 2)}
    sn = si.snapshot_prefix({"l0": st}, at=100)
    tag, data = sn["l0"]
    assert tag == "inplace" and set(data) == {"S", "hist"}
    assert all(torch.equal(data[k], tap[k]) and data[k].data_ptr() != tap[k].data_ptr() for k in tap)
    assert 100 not in st["_at"] and 90 in st["_at"]                    # consumed once, other taps kept
    assert all(torch.equal(st[k], live[k]) for k in live)              # the live state untouched
    assert si.restore_prefix({"l0": st}, sn)                           # restore writes the tapped state into the live tensors in place
    assert all(torch.equal(st[k], tap[k]) for k in tap)


def test_untapped_slots_and_no_at_use_the_live_state():
    a, b = _state("cpu", 0), _state("cpu", 3)
    b["_at"] = {7: _state("cpu", 1)}
    sn = si.snapshot_prefix({"a": a, "b": b}, at=100)                  # a: no taps, b: none at 100
    assert torch.equal(sn["a"][1]["S"], a["S"]) and torch.equal(sn["b"][1]["S"], b["S"])
    sn = si.snapshot_prefix({"b": b})                                  # at=None: taps ignored, not consumed
    assert torch.equal(sn["b"][1]["S"], b["S"]) and 7 in b["_at"]


def test_partial_tap_keeps_the_other_live_keys():
    st = _state("cpu", 0)
    st["_at"] = {5: {"S": torch.zeros(2, 4, 8, 8)}}
    data = si.snapshot_prefix({"l0": st}, at=5)["l0"][1]
    assert torch.equal(data["S"], torch.zeros(2, 4, 8, 8)) and torch.equal(data["hist"], st["hist"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_gpu_tapped_snapshot_is_pinned(monkeypatch):
    st, tap = _state("cuda", 0), _state("cuda", 1)
    st["_at"] = {64: tap}
    data = si.snapshot_prefix({"l0": st}, at=64)["l0"][1]
    assert all(v.device.type == "cpu" and v.is_pinned() and torch.equal(v, tap[k].cpu()) for k, v in data.items())


def test_tapped_snapshot_leaves_deferred_live_rows_untouched(monkeypatch):
    """a tapped/held mark at n-1 must not settle row n-1's deferred live store onto the mark or clear the live count"""
    import sys
    import types
    import kyojin_core.backends as B
    from kyojin_core.graph.block_math import delta_rule
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.spec import kda_rec

    H, DK, DV = 2, 8, 8

    def apply(S, x, n):
        if n:
            k, g, v, b = kda_rec.xrec_views(x[:n], H, DK, DV, False)
            S.copy_(delta_rule(get_ops("torch"), None, k[:, :, None], v[:, :, None], g, b[:, :, None], S.clone())[1])

    kt = types.ModuleType("kyojin_core.backends.kda_triton")
    kt.keep_buffers = lambda S: (S.new_zeros((3, kda_rec.xrec_width(*S.shape))), torch.zeros(16, dtype=torch.int32))
    kt.kda_settle = lambda S, zrec, zn, g_scalar: (apply(S, zrec, int(zn[0])), zn.zero_())
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.kda_triton", kt)
    monkeypatch.setattr(B, "kda_triton", kt, raising=False)

    g = torch.Generator().manual_seed(1)
    x = torch.zeros(40, kda_rec.xrec_width(H, DK, DV))
    k, gg, v, b = kda_rec.xrec_views(x, H, DK, DV, False)
    k.copy_(torch.nn.functional.normalize(torch.randn(40, H, DK, generator=g), dim=-1))
    gg.copy_(-torch.rand(40, H, DK, generator=g) * 0.1)
    v.copy_(torch.randn(40, H, DV, generator=g))
    b.copy_(torch.rand(40, H, generator=g))

    at39 = torch.zeros(H, DK, DV)
    apply(at39, x, 39)
    at40 = at39.clone()
    apply(at40, x[39:], 1)

    for mode in ("tap", "held"):
        st = {"hist": torch.ones(3, 4), "S": at39.clone()}
        if mode == "tap":
            si.tap_put(st, 39, {"S": st["S"].clone(), "hist": st["hist"].clone()})
            monkeypatch.setattr(si, "_held_at", lambda _s, _n: None)
        else:
            held = {"S": st["S"].clone(), "hist": st["hist"].clone()}
            monkeypatch.setattr(si, "_held_at", lambda _s, _n, _h=held: _h)
        z, zn = kda_rec.keep_of(st)
        z[0] = x[39]
        zn[0] = 1
        st[kda_rec.SCALAR] = False
        snaps = si.snapshot_prefix({"rec0": st}, at=39)
        assert int(st[kda_rec.COUNT][0]) == 1                             # live deferred row still pending
        kda_rec.settle(st)
        assert torch.allclose(st["S"], at40, atol=1e-6)                   # live reply gets row n-1
        assert si.restore_prefix({"rec0": st}, snaps)
        assert torch.allclose(st["S"], at39, atol=1e-6)                   # saved mark stays at n-1


def test_deferred_store_survives_every_state_path(monkeypatch):
    """a recurrent state with deferred live rows must stay exact across snapshot (park/disk), exact-end clone (+ into_buffers + new prompt rows), and SlotArena adopt"""
    import sys
    import types
    import kyojin_core.backends as B
    from kyojin_core.graph.arena import SlotArena
    from kyojin_core.graph.block_math import delta_rule
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.spec import kda_rec

    H, DK, DV = 2, 8, 8

    def apply(S, x, n):
        if n:
            k, g, v, b = kda_rec.xrec_views(x[:n], H, DK, DV, False)
            S.copy_(delta_rule(get_ops("torch"), None, k[:, :, None], v[:, :, None], g, b[:, :, None], S.clone())[1])

    def make_rows(T, seed):
        g = torch.Generator().manual_seed(seed)
        x = torch.zeros(T, kda_rec.xrec_width(H, DK, DV))
        k, gg, v, b = kda_rec.xrec_views(x, H, DK, DV, False)
        k.copy_(torch.nn.functional.normalize(torch.randn(T, H, DK, generator=g), dim=-1))
        gg.copy_(-torch.rand(T, H, DK, generator=g) * 0.1)
        v.copy_(torch.randn(T, H, DV, generator=g))
        b.copy_(torch.rand(T, H, generator=g))
        return x

    kt = types.ModuleType("kyojin_core.backends.kda_triton")
    kt.keep_buffers = lambda S: (S.new_zeros((3, kda_rec.xrec_width(*S.shape))), torch.zeros(16, dtype=torch.int32))
    kt.kda_settle = lambda S, zrec, zn, g_scalar: (apply(S, zrec, int(zn[0])), zn.zero_())
    monkeypatch.setitem(sys.modules, "kyojin_core.backends.kda_triton", kt)
    monkeypatch.setattr(B, "kda_triton", kt, raising=False)

    x, more = make_rows(40, 1), make_rows(3, 9)
    at39 = torch.zeros(H, DK, DV)
    apply(at39, x, 39)
    at40 = at39.clone()
    apply(at40, x[39:], 1)
    at43 = at40.clone()
    apply(at43, more, 3)

    def pending():
        st = {"hist": torch.ones(3, 4), "S": at39.clone()}
        z, zn = kda_rec.keep_of(st)
        z[0] = x[39]
        zn[0] = 1
        st[kda_rec.SCALAR] = False
        return st

    # 1. Live snapshot (park / disk / mark at n)
    st = pending()
    sn = si.snapshot_prefix({"rec0": st})
    dst = {"hist": torch.zeros(3, 4), "S": torch.zeros_like(at40)}
    assert si.restore_prefix({"rec0": dst}, sn) and torch.allclose(dst["S"], at40, atol=1e-6)

    # 2. Exact-end clone_prefix + continuing prompt rows + no LATE keys leaked
    a, b = pending(), {}
    assert si.clone_prefix({"rec0": a}, {"rec0": b}, 40, src_pos=40)
    assert not (set(b) & set(kda_rec.LATE))
    kda_rec.settle(a)
    kda_rec.settle(b)
    assert torch.allclose(a["S"], at40, atol=1e-6) and torch.allclose(b["S"], at40, atol=1e-6)
    apply(b["S"], more, 3)
    assert torch.allclose(b["S"], at43, atol=1e-6)

    # 3. Exact-end clone into a session that had its own deferred buffers (buffers_of / into_buffers)
    a, prev = pending(), pending()
    prev["S"].zero_()
    had = si.buffers_of({"rec0": prev})
    b = {}
    assert si.clone_prefix({"rec0": a}, {"rec0": b}, 40, src_pos=40)
    si.into_buffers({"rec0": b}, had)
    kda_rec.settle(b)
    assert torch.allclose(b["S"], at40, atol=1e-6)

    # 4. SlotArena adoption settles deferred rows and refuses arena S views afterward
    st = pending()
    node = types.SimpleNamespace(state="rec0", block="gdn", params=dict(n_k=H, n_v=H, dk=DK, dv=DV, conv_k=4, gate_act="silu"), weights={}, ins=())
    ar = SlotArena(types.SimpleNamespace(nodes=[node]), 4, 256, "cpu")
    ar.fixed = {"rec0": ("hist", "S")}
    ex = types.SimpleNamespace(state={"rec0": st})
    assert ar.adopt(0, ex)
    assert torch.allclose(st["S"], at40, atol=1e-6)
    assert kda_rec.live(st) is None
