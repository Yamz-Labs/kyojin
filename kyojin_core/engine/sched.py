# SPDX-License-Identifier: MIT
"""kyojin_core.engine.sched: the serving scheduler's POLICY, written once for every backend (no mlx / torch import).

Prefix reuse (kept sessions: pc_keep / pc_min, grid + tail reuse marks: default_cuts / mark_plan, the lone-request threshold solo_need),
prefill snapshot points (tail_point / turn_cut / want_points), shared-prefix leaders and the cross-lane batched prefill planner (bp_plan_ragged).
The engines (server/batch_engine.py on torch, server/mlx_batch.py + server/mlx_engine.py on MLX) call these; they keep only the
hardware hooks (prefill / decode / snapshot / restore)."""
from __future__ import annotations


from kyojin_core import settings
from kyojin_core._env import env_int
from kyojin_core.engine.chunk import PF_TAIL_ROWS
from kyojin_core.engine.prefix_cache import PrefixPolicy, common_prefix as lcp, shared_point   # noqa: F401  (lcp: re-exported)


def tail_point(n: int, G: int) -> int:
    """deepest multiple of G strictly inside a prompt of n tokens (0 = none): the restore point of any request that shares this prompt but
    the last < G tokens (another user suffix, a re-templated chat turn, a BPE merge at the prompt end)"""
    G = max(1, int(G))
    return ((int(n) - 1) // G) * G if n > G else 0


def turn_cut(cuts, pos: int, n: int) -> int:
    """the deepest chat turn cut strictly inside (pos, n), 0 = none. Turn cuts (Rendered.cut_texts -> token_cuts: the conversation without its
    generation prompt, the shared system prefix) are prefix snapshot points, as in V1, so the next turn of a chat restores them even when the
    template re-renders the previous assistant turn (an empty think block dropped) and the prompt is not on the chunk grid. A restore from a cut
    reads the rest in other pieces than a fresh prefill: mathematically exact, not bit-identical (as the continuation path; Q35 KL 2.7e-3 vs fresh
    = the 8192 vs 1024 piece variance 2.5e-3). Cost: the cut splits the prefill, one more pass over the weights for the few tokens after it; raw
    /v1/completions prompts carry no cuts. Served q27 agent grow 2K-32K (1 agent): session reuse 0.672 -> 0.875, turn TTFT p50 3.68 -> 1.99 s,
    p95 6.34 -> 2.60 s, cold TTFT unchanged; replay sample reuse 0 -> 0.681 (V1 0.687)."""
    if not cuts:
        return 0
    return max((int(x) for x in cuts if pos < int(x) < n), default=0)


def bp_plan_ragged(left: list, room: list, budget: int, least=None) -> tuple:
    """ragged batched prefill pass: each lane i reads rows[i] rows (1 <= rows[i] <= room[i]) with sum(rows) <= max(len(room), budget * 17 / 16).
    Water-filling: short lanes finish in the same pass while longer lanes absorb the remaining row budget (eliminating min(room) tail-pass fragmentation).
    The last sixteenth is for a lane that would stop a few rows short of its room: they would cost it a pass of their own (2 rows: 37-49 ms, DS4.1 Mac).
    least: rows lane i has to read more than in one pass (Stepper.half_read, 0 = any number); the pass may then go over the budget by them.
    Returns (rows: list[int], ending: list[int]): `ending` = lane indices whose prompt completes on this pass."""
    n = len(room)
    want = [max(1, int(rm)) for rm in room]
    bud = max(n, int(budget))
    if sum(want) <= bud:
        rows = want
    else:
        rows = [0] * n
        rem = bud
        idx = sorted(range(n), key=lambda i: want[i])
        for pos, i in enumerate(idx):
            left_n = n - pos
            share = max(1, rem // left_n)
            take = min(want[i], max(share, least[i] + 1) if least else share)
            rows[i] = take
            rem = max(0, rem - take)
        rem += bud // 16
        for i in idx:
            if 0 < want[i] - rows[i] <= rem:
                rem -= want[i] - rows[i]
                rows[i] = want[i]
    ending = [i for i, (r, lf) in enumerate(zip(rows, left)) if r == lf]
    return rows, ending


def grid_points(n: int, C: int, keep: int) -> list:
    """the last `keep` multiples of C strictly below n (deepest first, > 0): the grid marks of the solo path / disk tier"""
    C = max(1, int(C))
    last = ((n - 1) // C) * C
    return [p for p in (last - j * C for j in range(max(0, int(keep)))) if p > 0]


def want_points(ids, pos: int, G: int, C: int, others=(), n_keep_c: int = 3, cuts=(), forks=()) -> list:
    """sorted prefix points p (pos < p < len(ids)) worth a snapshot (and a prefill cut): the tail point (tail_point), the last n_keep_c
    multiples of C (same as the solo path / disk tier), and for every other prompt `o` (with `need` = the position it already holds) the
    G-floor of the common prefix when `o` has not read past it yet. All these points are multiples of G or C, i.e. cuts a fresh prefill makes too;
    plus the deepest of the request's chat turn cuts (turn_cut), which is not; a turn cut at or past the tail point supersedes it (the lane
    budget of n_snaps = 2 x slots holds one cut + one leave snapshot per lane). `forks`: the divergence points learned against earlier prompts
    (Engine._fork_cut): each one inside (pos, n) is a point too, whatever the turn cut: a chat prompt always has a deeper turn cut, which used to
    shadow the fork (the shared system prompt of N agents was then only restorable at its last grid multiple)."""
    n = len(ids)
    pts = {int(f) for f in forks or () if pos < int(f) < n}
    tc = turn_cut(cuts, pos, n)
    if tc:
        pts.add(tc)
    t = tail_point(n, G)
    if t > pos and t > tc:
        pts.add(t)
    pts.update(p for p in grid_points(n, C, n_keep_c) if p > pos)
    for o, held in others:
        p = PrefixPolicy.wait_point(o, held, ids, pos, G)          # where `o` would wait behind this prompt: save it
        if p:
            pts.add(p)
    return sorted(pts)


def leaders(lanes: list, G: int) -> list:
    """the prefilling lanes worth advancing this tick: a lane L is a follower (skipped) while another prefilling lane O holds at least as much
    of their common prefix (ties: the earlier lane leads) and has not reached its G-floor point p yet: O snapshots p (want_points) and L
    restores it instead of reading the same rows in parallel. The lane with the most of a shared prefix always leads (no deadlock)."""
    out = []
    for i, L in enumerate(lanes):
        follow = False
        for j, O in enumerate(lanes):
            if O is L or not (O.pos > L.pos or (O.pos == L.pos and j < i)):
                continue
            if PrefixPolicy.wait_point(L.s.ids, L.pos, O.s.ids, O.pos, G):
                follow = True
                break
        if not follow:
            out.append(L)
    return out or list(lanes)


_KEEP_DEFAULT = [2]

def pc_keep() -> int:
    """finished sessions kept for prefix reuse (their KV stays resident): KYOJIN_PC_KEEP, default max(2, slots) (one conversation per user
    slot: admission drops kept sessions oldest first when memory is short); 0 = no reuse (kill)"""
    return env_int("KYOJIN_PC_KEEP", _KEEP_DEFAULT[0], lo=0)


def pc_min() -> int:
    """a kept session is reused when at least this many leading tokens match (below it a full prefill is as cheap): KYOJIN_PC_MIN, default 256"""
    return max(1, settings.get("KYOJIN_PC_MIN"))


def pc_tail() -> int:
    """with no turn cut from the template (completions API), the reuse snapshot is taken this many tokens before the prompt end instead of at it:
    BPE merges the last prompt token with what a follow-up appends ('.\\n\\n' + '\\n\\n...' -> '.\\n\\n\\n\\n'), so the follow-up shares len-1 tokens and a
    recurrent / hybrid state snapshotted at len cannot be reused at all (Qwen 27B RTX: 4 users on P + suffix re-prefilled 4 x 7.8K, TTFT 18-24 s).
    1 token"""
    return 1


def pc_grid() -> int:
    """with no turn cut from the template (completions API), the row grain of the extra reuse marks below the tail one. A request that shares only a LEADING part of a
    kept prompt (the same 6K document, another question: 6000 of 6200 tokens) cannot reuse a recurrent / ring state marked only 8 tokens before the kept prompt's end,
    so it was read again from 0 (Strix q35 / glm / fn: sequential 6K+200 prefix, cached 0 on every request). One mark per grid multiple lets it resume from the deepest
    one below the divergence. 4096 = the Strix solo prefill chunk (SOLO_CHUNK_ROWS), so a mark falls on a chunk edge and splits no forward (2048: fn prefill 0.92x)"""
    return 4096


def pc_grid_max() -> int:
    """most grid marks of one prompt (state_iface.lead_snaps_max() keeps 8 per session, the tail one included, and drops the rest after copying them)"""
    return 6


def pc_grid_for(batch_spec: bool) -> int:
    """grid mark grain for this server: a server that can run batched speculative decode keeps the 4096-row grid (its batched draft head
    verifies against that hidden state); a single-session / no-batch-spec server has no batched draft acceptance to lose and uses the 8192
    grid, which lets a dense prefill run its 8192-row chunk (amortises the weight dequant) instead of two 4096 chunks"""
    return pc_grid() if batch_spec else 8192


def default_cuts(ids, cuts=(), tail=True, grid: int | None = None) -> tuple:
    """the caller's turn cuts inside the prompt, else one cut pc_tail() tokens before its end (when prefix reuse is on, the prompt is long enough and
    `tail`: False when the engine's state rewinds in place to any length, i.e. pure row-counter KV, which needs no marked snapshot), preceded by
    the grid marks pc_grid() (evenly thinned to pc_grid_max(), the deepest kept; a grid mark with at most PF_TAIL_ROWS rows between it and the
    prompt-end mark is dropped: those rows are read in the tail chunk anyway, and the mark would only cut a short extra forward off, which re-pays
    the per-chunk fixed cost - weight dequant, per-expert GEMM launches - on every op class)"""
    out = tuple(int(c) for c in (cuts or ()) if 0 < int(c) < len(ids))
    t = pc_tail()
    if not out and tail and t > 0 and pc_keep() > 0 and len(ids) - t >= pc_min():
        end = len(ids) - t
        g, top = (pc_grid() if grid is None else int(grid)), pc_grid_max()
        marks = [c for c in range(g, end, g) if c >= pc_min()] if g > 0 and top > 0 else []
        marks = [c for c in marks if end - c > PF_TAIL_ROWS]
        if len(marks) > top:
            marks = marks[::-1][::-(-len(marks) // top)][::-1]
        out = (*marks, end)
    return out


RESUME_BACK = tuple(4096 << i for i in range(6))     # 4K .. 128K tokens before the end of a prompt


def resume_points(n: int, cached: int = 0, cuts=()) -> list:
    """the positions of an n-token prompt where a resume mark is wanted on a state that cannot rewind, ascending: RESUME_BACK before its
    end, past the reused prefix and pc_min(). NOT cuts: no prefill pass is split for them -- the first pass that ends at or after one takes
    the mark (lane_ops.mark_resume), so a prompt read in one pass gets none. One with a cut at most PF_TAIL_ROWS after it is dropped, as the
    grid marks next to the prompt end are (default_cuts): the cut's own mark is that close (a pass ends there)"""
    lo = max(int(cached or 0), pc_min() - 1)
    return [n - back for back in reversed(RESUME_BACK) if n - back > lo and not any(0 <= int(c) - (n - back) <= PF_TAIL_ROWS for c in cuts)]


def mark_plan(cuts, cached: int, keep: bool = True) -> tuple:
    """the prefill split points of a request (decoders' mark_at): its turn cuts past the reused prefix, in order. The last one is the prompt-end mark
    (sess["psnap"]); the earlier ones (the system / developer lead of a chat) are lead marks (state_iface.mark_prefix(lead=True)). () = no mark."""
    if not keep:
        return ()
    return tuple(c for c in sorted({int(c) for c in (cuts or ())}) if c > int(cached or 0))


def pc_solo_frac() -> float:
    """a LONE request takes a kept-session prefix hit (plain batched decode, no draft) only when the reuse covers at least this fraction of its prompt; below it the
    speculative single-session path wins (Qwen 27B RTX: spec ~80 vs plain ~44 tok/s, a short shared prefix saves < 1 s of prefill). 0.5"""
    return 0.5


def pc_solo_abs() -> int:
    """a lone request's prefix hit of at least this many tokens is taken whatever pc_solo_frac() says: the floor is there because a SHORT hit
    (a shared system prompt) saves less prefill than the speculative path gains in decode; an edited / compacted 8K agent conversation reuses
    1-2K tokens, a fraction of 0.15-0.4 of its prompt, and used to be read again from 0 (2 agents at 8K: edit and compact 0 cached).
    1024 tokens"""
    return 1024


def solo_need(n_ids: int, floor: bool = True) -> int:
    """the prefix reuse a lone request needs to leave the speculative single-session path for a kept session (see pc_solo_frac, pc_solo_abs).
    floor=False: the pc_solo_abs floor does not apply (the kept session would decode the whole request plain: a batch slot with no draft head),
    the fraction alone decides (Hy4 Strix 32K after a 4u@8K wave: an 8138-token kept hit, 0.26 of the prompt, decoded 128 tokens plain at
    13.5 tok/s where the speculative single session does 22)"""
    frac = int(pc_solo_frac() * n_ids)
    ab = pc_solo_abs() if floor else 0
    return max(pc_min(), min(frac, ab) if ab > 0 else frac)
