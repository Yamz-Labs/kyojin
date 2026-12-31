"""THE rewind of a KDA / GDN recurrent state, every backend (rewind): the recurrence re-runs on the kept rows of the last verify call, the model does not.
Two ways a call leaves its rows:
- arrays that are values: the block declares capture(be, state, fn, arrays), arrays = the inputs of the recurrence for its rows, fn(arrays, keep, before)
  -> {state key: array} from the snapshot `before` the call (a function closed over static sizes / weights, never over traced arrays). The Stepper
  collects the captures (be._rec_cap is a list) as EXPLICIT outputs of its compiled program (keys added to a state inside a compiled step are not
  written back on a replay) and attaches them to their states for one step.
- buffers written in place under a captured graph (state_iface.KdaRecurrent): an armed verify call of T rows records the state it
started from (S0, one [H, DK, DV] snapshot) and its T rows of fp32 inputs (k, g, v, beta: a few KiB per row); a rewind to `keep` rows re-runs
the same recurrence on the first `keep` rows from S0. Per slot that is one S copy instead of one per verify row (GLM: 34 layers x 4 MiB
x depth + 1 rows = 1088 MiB -> 136 MiB + 4 MiB of inputs), and the verify pass writes S once instead of per row.

The replay runs the recording engine's own per-row ops (Triton kernel / graph delta_rule), so the rewound S is bitwise the state a call of `keep`
rows would have left. Records live in state["_srec"] ([1, H, DK, DV] S0), state["_xrec"] ([rows, xrec_width] packed inputs); state["_xg"] says
whether g is per head (scalar) and state["_xk"] which engine recorded ("triton" / "torch")."""
from __future__ import annotations

from kyojin_core.graph.block_math import delta_rule
from kyojin_core.graph.gdn_ops import rec_vals
from kyojin_core.graph.ops import get_ops


KEY = "_cap"


def capture(be, state, fn, arrays) -> None:
    """called by a recurrent block on every step; records only while the Stepper collects"""
    sink = getattr(be, "_rec_cap", None)
    if sink is not None and state is not None:
        sink.append((state, fn, tuple(arrays)))


def get(state):
    return rec_vals(state).get(KEY)


def attach(state, fn, arrays) -> None:
    rec_vals(state)[KEY] = (fn, tuple(arrays))


def drop(state) -> None:
    rec_vals(state).pop(KEY, None)


def rewind(state, keep: int, before) -> bool:
    """`state` := `before` the last verify call + its first `keep` rows; False = that call left no rows (the caller restores + replays)"""
    st, keep = rec_vals(state), int(keep)
    if keep < 1:
        return False
    if st.get(KEY) is not None:
        fn, arrays = st[KEY]
        upd = fn(arrays, keep, before) if before else None
        if upd is None:
            return False
        st.update(upd)
        drop(state)
        return True
    if armed(st, keep):
        st["hist"].copy_(st["_hrec"][keep - 1])
        replay(st, keep)
        return True
    if "_xrec" not in st and "_hrec" in st and "_srec" in st and st["_srec"].shape[0] >= keep:      # per-row S records
        st["hist"].copy_(st["_hrec"][keep - 1])
        st["S"].copy_(st["_srec"][keep - 1])
        return True
    return False


KEPT, COUNT, SCALAR = "_zrec", "_zn", "_zg"        # a state whose store is put off: its kept input rows, their count (on the device), g per head
LATE = (KEPT, COUNT, SCALAR)


def live(state):
    """the recurrent state [H, DK, DV] a batched launch may leave behind its rows: an owned S, or the one row of a served {conv, rec} state that owns its
    buffer (a view of a slot arena is read by the arena's launches, a history of verify rows by the rewind: None)"""
    if not isinstance(state, dict):
        return None
    if "S" in state:
        S = state["S"]
        return S if S is not None and getattr(S, "_base", None) is None else None
    r = state.get("rec")
    return r[0, 0] if r is not None and "conv" in state and r.dim() == 5 and tuple(r.shape[:2]) == (1, 1) and r._base is None else None


def store_now(state: dict) -> None:
    """the state gets another layout: settled, without kept rows"""
    settle(state)
    for k in LATE:
        state.pop(k, None)


def keep_of(state: dict):
    """(kept rows, count) buffers of a state one batched launch may leave behind its rows (kda_triton.kda_recurrence keep=), made on first use; None: another
    layout. A verify call of an armed state settles before it records S0 (rec_rows.InPlaceRec.open)"""
    S = live(state)
    if S is None or S.dim() != 3 or str(S.dtype) != "torch.float32":
        return None
    if KEPT not in state:
        from kyojin_core.backends.caps import capturing
        if capturing():
            return None
        from kyojin_core.backends.kda_triton import keep_buffers
        state[KEPT], state[COUNT] = keep_buffers(S)
    return state[KEPT], state[COUNT]


def settle(state) -> None:
    """S := the state after every row it was given. Every reader or writer of S other than the batched launch calls this first"""
    if isinstance(state, dict) and KEPT in state and SCALAR in state:
        from kyojin_core.backends.kda_triton import kda_settle
        kda_settle(live(state), state[KEPT], state[COUNT], state[SCALAR])


def forget(state) -> None:
    """S was overwritten: the kept rows belong to the state before"""
    if isinstance(state, dict) and COUNT in state:
        state[COUNT].zero_()


def xrec_width(H: int, DK: int, DV: int) -> int:
    """fp32 values per recorded row: k [H, DK] | g [H, DK] (a per-head g uses its first H) | v [H, DV] | beta [H]"""
    return H * (2 * DK + DV + 1)


def xrec_views(x, H: int, DK: int, DV: int, g_scalar: bool):
    """(k [R, H, DK], g [R, H, DK] or [R, H], v [R, H, DV], beta [R, H]) views of a packed record x [R, xrec_width]: unit stride inside a row
    and over heads, row stride xrec_width (the layouts the recurrence kernel reads its inputs with)"""
    R = x.shape[0]
    o_g, o_v, o_b = H * DK, 2 * H * DK, 2 * H * DK + H * DV
    k = x[:, :o_g].view(R, H, DK)
    g = x[:, o_g:o_g + H].view(R, H) if g_scalar else x[:, o_g:o_v].view(R, H, DK)
    v = x[:, o_v:o_b].view(R, H, DV)
    b = x[:, o_b:o_b + H].view(R, H)
    return k, g, v, b


def armed(state: dict, T: int) -> bool:
    """the state holds replay records for a call of T rows (state_iface.KdaRecurrent.arm)"""
    return "_srec" in state and "_xrec" in state and "_hrec" in state and state["_xrec"].shape[0] >= T and state["_hrec"].shape[0] >= T


def record_torch(state: dict, S, k, g, v, b) -> None:
    """torch path of an armed call: S0 and the call's input rows (before the call updates S)"""
    T = k.shape[0]
    H, DK, DV = S.shape
    gs = g.dim() == 2
    state["_srec"][0].copy_(S)
    for dst, src in zip(xrec_views(state["_xrec"][:T], H, DK, DV, gs), (k, g, v, b)):
        dst.copy_(src)
    state["_xg"], state["_xk"], state["_xd"] = gs, "torch", (g.dtype, b.dtype)   # fp32 holds bf16 / fp16 exactly: cast back, same exp / products


def replay(state: dict, keep: int) -> None:
    """state S := the state after the first `keep` rows of the last armed call (from its S0 + recorded inputs)"""
    S, s0, x = state["S"], state["_srec"][0], state["_xrec"]
    H, DK, DV = S.shape
    gs = bool(state.get("_xg", False))
    if state.get("_xk") == "triton":
        from kyojin_core.backends.kda_triton import kda_replay
        kda_replay(S, s0, x, int(keep), gs)
        return
    k, g, v, b = xrec_views(x[:int(keep)], H, DK, DV, gs)
    xd = state.get("_xd")
    if xd is not None:
        g, b = g.to(xd[0]), b.to(xd[1])
    S.copy_(delta_rule(get_ops("torch"), None, k[:, :, None], v[:, :, None], g, b[:, :, None], s0)[1])
