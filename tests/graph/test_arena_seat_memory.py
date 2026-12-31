"""a session joins the slot arena without a second, armed copy of the state the pool already holds: N sessions arming together filled a 24 GiB card (one
8-user decode step on a hybrid model failed with out of memory), and sizing that copy made 4 users decode plain. No memory to join = per-set graphs."""
import collections
import types

import pytest

torch = pytest.importorskip("torch")

import kyojin_core.graph.gdn_state_kinds as GK  # noqa: E402  (registers GdnRecurrent)
from kyojin_core.graph import arena as A  # noqa: E402
from kyojin_core.graph.gdn_ops import gdn_conv_width  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec import state_iface as SI  # noqa: E402

K, C, H, DK, DV, ROWS = 4, 6, 2, 3, 3, 4


def _gdn(rows=1):
    """the CUDA gdn layout, armed for `rows` verify rows"""
    conv, rec = torch.randn(1, C, gdn_conv_width(K, rows)), torch.randn(1, rows, H, DK, DV)
    return {"m": {"conv": conv, "rec": rec, "_K": K, "_hist": rows, "_R": rows}}


def _kda(rows=1):
    """the {hist, S} layout: its per-row records are buffers of their own"""
    st = {"m": {"hist": torch.randn(K - 1, C), "S": torch.randn(H, DK, DV)}}
    if rows > 1:
        SI.arm_states(st, rows)
    return st


def _pool(states, fixed=None):
    node = types.SimpleNamespace(state="m", block="gdn", params={}, weights={}, ins=(), outs=())
    hook = types.SimpleNamespace(arena=True, arena_verify=lambda be: True, **({"arena_fixed": lambda be: fixed} if fixed else {}))
    ar = A.SlotArena(types.SimpleNamespace(nodes=[node]), 4, 256, "cpu")
    exs = {i: types.SimpleNamespace(state=st, rope_delta=0) for i, st in enumerate(states)}
    assert ar.why_not(types.SimpleNamespace(gdn_batch=hook), types.SimpleNamespace(g=types.SimpleNamespace(nodes=[node]))) is None
    pool = SessionPool.__new__(SessionPool)
    pool.__dict__.update(sess={i: {"ex": e, "pos": 3} for i, e in exs.items()}, arena_rows=ROWS, _arena=ar, dev="cpu", max_sessions=4, _ag={})
    assert ar.plan(exs[0], 1)                       # sized on whatever the first state is; the rows below are what the pool records
    ar.rows = ROWS
    return pool, ar, exs


def _full_card(monkeypatch, cls):
    def arm(self, state, rows):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(cls, "arm", arm)


@pytest.mark.parametrize("had", [1, ROWS, 9])                 # unarmed (a prompt just read), the pool's depth, a lone drafted run's deeper one
def test_a_joining_session_moves_its_live_state_and_arms_nothing(monkeypatch, had):
    pool, ar, exs = _pool([_gdn(), _gdn(had), _gdn(had)])
    assert pool.arena_seat(ar, 0), ar.off_why                 # the pool is built from this one
    _full_card(monkeypatch, GK.GdnRecurrent)
    for i in (1, 2):
        before = {k: v.clone() for k, v in exs[i].state["m"].items() if torch.is_tensor(v)}
        assert pool.arena_seat(ar, i), ar.off_why
        st = exs[i].state["m"]
        assert st["rec"].shape[1] == ROWS and st["conv"].shape[-1] == gdn_conv_width(K, ROWS)
        assert torch.equal(st["conv"][..., :K], before["conv"][..., :K]) and torch.equal(st["rec"][:, 0], before["rec"][:, 0])
        assert st["_hist"] == st["_R"] == ROWS and ar.ready(i, exs[i])
        assert SI.snapshot_states(exs[i].state)["m"] == {"_armed": True}          # a verify rewinds it in place


def test_a_joining_session_gets_the_pool_records_without_allocating_its_own(monkeypatch):
    pool, ar, exs = _pool([_kda(), _kda()], fixed=("hist", "S"))
    assert pool.arena_seat(ar, 0), ar.off_why
    _full_card(monkeypatch, SI.KdaRecurrent)
    S = exs[1].state["m"]["S"].clone()
    assert pool.arena_seat(ar, 1), ar.off_why
    st = exs[1].state["m"]
    assert torch.equal(st["S"], S) and set(ar.records["m"]) <= set(st) and st["_hrec"].shape[0] == ROWS


def test_no_memory_to_build_the_pool_leaves_the_session_on_its_own_state(monkeypatch):
    pool, ar, exs = _pool([_gdn(), _gdn()])
    mine = exs[0].state["m"]["rec"]
    _full_card(monkeypatch, GK.GdnRecurrent)
    assert pool.arena_seat(ar, 0) is False                    # not an error: the step goes on over the per-set graphs
    assert ar.slot == {} and ar.t == {} and ar.off_why and exs[0].state["m"]["rec"] is mine
    pool.arena_get = lambda sids: None if ar.off_why else ar
    assert pool._arena_decode([0, 1], {0: 1, 1: 2}) is None


def test_no_memory_to_join_a_built_pool_frees_the_slot(monkeypatch):
    pool, ar, exs = _pool([_gdn(), _gdn()])
    assert pool.arena_seat(ar, 0)

    def adopt(sid, ex):
        ar.slot[sid] = ar.free.pop()
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(ar, "adopt", adopt)
    free = len(ar.free)
    assert pool.arena_seat(ar, 1) is False
    assert list(ar.slot) == [0] and len(ar.free) == free and ar.off_why is None and ar.t and ar.off_transient


def test_other_errors_still_go_up(monkeypatch):
    pool, ar, _ = _pool([_gdn()])
    monkeypatch.setattr(ar, "adopt", lambda sid, ex: (_ for _ in ()).throw(KeyError("x")))
    with pytest.raises(KeyError):
        pool.arena_seat(ar, 0)


def test_sizing_counts_no_history_the_pool_holds(monkeypatch):
    from kyojin_core.backends import caps
    from kyojin_core.spec import batch_spec as BS
    monkeypatch.setattr(caps, "current", lambda: types.SimpleNamespace(accel=True))
    monkeypatch.setattr(BS, "alloc_free_bytes", lambda *a: 2 << 30)
    g = types.SimpleNamespace(config=dict(layer_types=["linear_attention"] * 48, linear_num_value_heads=64, linear_key_head_dim=128, linear_value_head_dim=128,
                                          num_key_value_heads=4, head_dim=256, hidden_size=1024, num_attention_heads=4))
    targets = [(types.SimpleNamespace(state={"m": {"conv": torch.zeros(1, 1, K), "rec": torch.zeros(1, 1, 1, 1, 1)}}), 64)] * 4
    assert not BS.spec_fits_delta(g, targets, 3)             # 4 sessions x 3 more rows of 48 layers: 2.25 GiB that no slot session allocates
    assert BS.spec_fits_delta(g, targets, 3, held={"m": ("conv", "rec")})


def test_admission_prices_one_history_row_for_a_pooled_session():
    """a queued request is priced on the sessions' fixed state: the rows a slot holds for them are not its own, and it arrives with one"""
    from kyojin_core.server.batch_vram import session_kv_rows
    pool, ar, exs = _pool([_gdn(ROWS)])
    assert pool.arena_seat(ar, 0), ar.off_why
    st = exs[0].state["m"]
    assert session_kv_rows(pool.sess[0])[2] == (st["conv"].numel() + st["rec"].numel() // ROWS) * 4


@pytest.mark.parametrize("had", [1, ROWS])
def test_admission_prices_one_history_row_before_a_session_sits_in_the_pool(had):
    """a fresh wave arrives before any session is in the pool: a state armed for more rows is priced as the one-row state it arrives as"""
    from kyojin_core.server.batch_vram import session_kv_rows
    pool, _, exs = _pool([_gdn(had)])
    st = exs[0].state["m"]
    assert session_kv_rows(pool.sess[0])[2] == (st["conv"].numel() + st["rec"].numel() // had) * 4


def test_the_pool_says_what_it_holds_only_at_the_depth_asked():
    pool, ar, _ = _pool([_gdn()])
    assert pool.arena_holds(ROWS) == ("m",) and pool.arena_holds(ROWS + 1) == ()
    ar.off_why = "refused"
    assert pool.arena_holds() == ()


def test_a_set_that_cannot_draft_for_memory_is_counted_and_said_once(capsys):
    eng = BatchGraphEngine.__new__(BatchGraphEngine)
    eng.stats = collections.Counter()
    assert eng._no_fit((1, 2)) is None and eng._bs_no_fit == (1, 2)
    eng._no_fit((1, 2))                                      # the per-set path asks the same set again
    eng._no_fit((3,))
    assert eng.stats["batch_spec_no_fit"] == 2 and capsys.readouterr().out.count("no device memory to draft") == 1
