"""In-place GDN rewind from the served kernels' per-row history (blocks_exl3_gdn_kda.GdnRecurrent armed): CPU emulation of the history conv / delta-rule layout
(conv inputs end-aligned in the wide conv_state, rec[:, t + 1] after row t, the last row in rec[:, 0], then the block's live-window fix-up), checked against a
row-by-row reference for every row count T <= R and every kept count. Plus the state_iface hooks (arm / reset / verify_pass / rewind_rows)."""
import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as bq  # noqa: E402
from kyojin_core.graph.gdn_ops import gdn_conv_width  # noqa: E402
from kyojin_core.spec import state_iface as si  # noqa: E402

K, R, C, H = 4, 5, 3, 2


def _gdn_kind():
    return next(k for k in si.KINDS if k.name == "gdn_recurrent")


def _ref(win0, s0, xs):
    """row-by-row: window = last K inputs, state s <- 0.5 s + x"""
    win, s, wins, ss = win0.clone(), s0.clone(), [], []
    for t in range(xs.shape[-1]):
        win = torch.cat([win[..., 1:], xs[..., t:t + 1]], -1)
        s = 0.5 * s + xs[0, :H, t].reshape(1, H, 1, 1)
        wins.append(win.clone()); ss.append(s.clone())
    return wins, ss


def _history_call(st, xs):
    """what the served kernels do with history=True (+ the gdn block's window fix-up)"""
    cv, rec = st["conv"], st["rec"]
    T, W = xs.shape[-1], cv.shape[-1]
    y = torch.cat([cv[:, :, :K], xs], -1)
    _, ss = _ref(cv[:, :, :K], rec[:, 0], xs)
    cv[:, :, W - K - T:] = y
    for t in range(T - 1):
        rec[:, t + 1] = ss[t]
    rec[:, 0] = ss[-1]
    cv[:, :, :K].copy_(cv[:, :, W - K:])


@pytest.mark.parametrize("T", range(2, R + 1))
def test_gdn_history_rewind_every_keep(T):
    g = torch.Generator().manual_seed(T)
    for keep in range(1, T + 1):
        st = {"spec": {"kind": "recurrent", "conv_k": K}}
        assert _gdn_kind().arm(st, R) and st["_R"] == R
        st["conv"] = torch.zeros(1, C, gdn_conv_width(K, R)); st["rec"] = torch.zeros(1, R, H, 1, 1)
        st["_K"], st["_hist"] = K, R
        st["conv"][:, :, :K] = torch.randn(1, C, K, generator=g); st["rec"][:, 0] = torch.randn(1, H, 1, 1, generator=g)
        win0, s0 = st["conv"][:, :, :K].clone(), st["rec"][:, 0].clone()
        xs = torch.randn(1, C, T, generator=g)
        snap = si.snapshot_states({"a": st})["a"]
        assert snap == {"_armed": True}                                  # O(1): no clone of the history buffers
        _history_call(st, xs)
        wins, ss = _ref(win0, s0, xs)
        assert si.rewind_states({"a": st}, {"a": snap}, keep, rows=T)
        assert torch.equal(st["conv"][:, :, :K], wins[keep - 1]), (T, keep)
        assert torch.equal(st["rec"][:, 0], ss[keep - 1]), (T, keep)


def test_gdn_arm_widens_an_allocated_state_and_keeps_it():
    st = {"spec": {"kind": "recurrent", "conv_k": K}, "conv": torch.randn(1, C, K), "rec": torch.randn(1, 1, H, 1, 1), "_K": K}
    c0, r0 = st["conv"].clone(), st["rec"].clone()
    assert si.arm_states({"a": st, "kv": {"spec": {"kind": "kv"}}}, R) == 1
    assert st["conv"].shape[-1] == gdn_conv_width(K, R) and st["rec"].shape[1] == R and st["_hist"] == R
    assert torch.equal(st["conv"][:, :, :K], c0) and torch.equal(st["rec"][:, 0], r0[:, 0])


def test_unarmed_gdn_still_replays_and_foreign_layout_is_not_armed():
    st = {"conv": torch.zeros(1, C, K), "rec": torch.zeros(1, 1, H, 1, 1)}
    sn = si.snapshot_states({"a": st})
    assert not si.rewind_states({"a": st}, sn, 1)
    assert not _gdn_kind().arm({"conv": torch.zeros(2, 2), "rec": torch.zeros(3, 4, 5)}, R)    # no _K: not the CUDA gdn layout


def test_static_kv_and_gdn_reset_in_place():
    kk = torch.ones(2, 8, 4)
    kv = {"kk": kk, "vv": kk.clone(), "n": 6}
    rec = {"conv": torch.ones(1, C, K), "rec": torch.ones(1, 1, H, 1, 1), "_K": K}
    other = {"spec": {"kind": "x"}, "buf": torch.ones(1)}
    si.reset_states({"kv": kv, "rec": rec, "o": other})
    assert kv["n"] == 0 and kv["kk"] is kk
    assert float(rec["conv"].abs().sum()) == 0 and float(rec["rec"].abs().sum()) == 0
    assert other == {"spec": {"kind": "x"}}


def test_verify_pass_flag_and_rewind_rows_default():
    assert not si.in_verify()
    with si.verify_pass():
        assert si.in_verify()
    assert not si.in_verify()
    st = {"a": {"k": [0] * 8, "n": 3}}
    sn = si.snapshot_states(st)
    st["a"]["n"] = 8
    assert si.rewind_states(st, sn, 2, rows=5) and st["a"]["n"] == 5


def test_armed_gdn_restore_refuses_instead_of_dropping_the_state():
    """the armed snapshot is the marker {'_armed': True}: restore_states must raise, not clear the slot to the marker (silent state drop)"""
    st = {"spec": {"kind": "recurrent", "conv_k": K}, "conv": torch.randn(1, C, gdn_conv_width(K, R)), "rec": torch.randn(1, R, H, 1, 1),
          "_K": K, "_hist": R}
    rec = st["rec"]
    sn = si.snapshot_states({"a": st})
    assert sn["a"] == {"_armed": True}
    with pytest.raises(RuntimeError, match="armed"):
        si.restore_states({"a": st}, sn)
    assert st["rec"] is rec and "conv" in st and st["_hist"] == R


def test_unarmed_gdn_restore_is_in_place_and_keeps_the_snapshot():
    st = {"conv": torch.randn(1, C, K), "rec": torch.randn(1, 1, H, 1, 1), "_K": K}
    conv, rec = st["conv"], st["rec"]
    sn = si.snapshot_states({"a": st})
    c0, r0 = conv.clone(), rec.clone()
    for _ in range(2):                                               # a second restore from the same snapshot is still exact
        conv.add_(1.0); rec.mul_(3.0)
        si.restore_states({"a": st}, sn)
        assert st["conv"] is conv and st["rec"] is rec               # same buffers (captured graphs keep their pointers)
        assert torch.equal(conv, c0) and torch.equal(rec, r0)
        rec.mul_(5.0)                                                # the live state moves on: the snapshot must not alias it
    assert torch.equal(sn["a"]["rec"], r0)
