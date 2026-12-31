"""The fast paths a loaded pack does not take: one line each, with the reason, printed once when the server has warmed (server/engine.py).

Every verdict is asked from the predicate the engine itself decides with (capture_safe, SlotArena.why_not, the `<block>_batch` hooks, gdn_serve.ba_refusal,
the bound drafter), so a line cannot disagree with what runs."""
from __future__ import annotations

from types import SimpleNamespace


def not_taken(graph, be, weights, *, head: bool, slots: int = 1, ctx: int = 4096, dev="cpu", arenas: bool = True, pool_head: bool | None = None,
              compiled: bool = True) -> list:
    """[(path, reason)] of a pack: its graph, the backend that serves it, weights(name) -> stored weight, head = a trained draft head is bound,
    arenas = the engine keeps its sessions in a pool that can hold them in one arena, pool_head = that pool's own rounds draft (None: as head; a head
    only a lone request drafts with leaves the pool's arena on)"""
    out = []
    cs = getattr(be, "capture_safe", None)
    if cs is not None and not cs():
        out.append(("captured step", getattr(be, "_graph_why", None) or "the backend refuses this graph's expert or window layers (capture_safe)"))
    out += _eager(graph, be) if not compiled else []
    out += _spec(be, head, slots)
    blocks = sorted({n.block for n in graph.nodes if n.state})
    if slots > 1:
        alone = [b for b in blocks if getattr(be, b + "_batch", None) is None]
        if alone:
            out.append(("one launch for several users", f"no batch hook for {', '.join(alone)}: run user by user"))
        out += _selected(graph, be)
        out += _arena(graph, be, head if pool_head is None else pool_head, slots, ctx, dev) if arenas else []
    return out + _shapes(graph, be) + _gate(graph, be, weights)


def _shapes(graph, be) -> list:
    """Shape-level fast-path refusals (off the hot path) so a new model prints at startup which fused/static attention or recurrent path its geometry misses."""
    from kyojin_core.backends import caps
    out, seen = [], set()

    def add(path: str, reason: str):
        if (path, reason) not in seen:
            seen.add((path, reason))
            out.append((path, reason))

    has_static = getattr(be, "static_kv_ok", None) is not None
    refusals = getattr(be, "shape_refusals", None)
    for n in getattr(graph, "nodes", ()):
        b, p, w = n.block, getattr(n, "params", None) or {}, getattr(n, "weights", None) or {}
        if has_static and b == "attn_gqa" and not p.get("window"):
            hd, nh, nkv = int(p.get("head_dim") or 0), int(p.get("n_head") or 0), int(p.get("n_kv") or 0)
            sinks = "sinks" if "sinks" in w else None
            if hd and nh and nkv and not be.static_kv_ok(nh, nkv, hd, 0, sinks):
                if not caps.tile_width(hd):
                    add("static gqa kv", f"head_dim={hd} is not a power of two in 16..512")
                if sinks is not None:
                    add("static gqa kv", "attention sinks use reference store")
                if nh % nkv != 0:
                    add("static gqa kv", f"n_head={nh} not divisible by n_kv={nkv}")
        elif has_static and b == "attn_mla":
            nh, kl = int(p.get("n_head") or 0), int(p.get("kv_lora") or 0)
            if nh and nh % 16:
                add("static mla kv", f"n_head={nh} is not a multiple of 16")
            if kl and kl % 128:
                add("static mla kv", f"kv_lora={kl} is not a multiple of 128")
        elif has_static and b == "attn_swa_pool":
            nh, hd, rat = int(p.get("n_head") or 0), int(p.get("head_dim") or 0), int(p.get("ratio") or 0)
            if nh and nh % 16:
                add("swa ring store", f"n_head={nh} is not a multiple of 16")
            if hd and not caps.tile_width(hd):
                add("swa ring store", f"head_dim={hd} is not a power of two in 16..512")
            if rat and (rat & (rat - 1)):
                add("swa ring store", f"ratio={rat} is not a power of two")
        if refusals is not None:
            for path, reason in refusals(n):
                add(path, reason)
    return out


def _eager(graph, be) -> list:
    """a traced backend whose step does not compile: the runs of stateless blocks still do, except across the blocks named here (graph/exec._seg_plan)"""
    ok = getattr(be, "seg_compile_blocks", frozenset())
    out = sorted({n.block for n in graph.nodes if not n.state and n.block not in ok and n.block not in ("embed", "lm_head")})
    return [("compiled step", "the states of this graph keep it eager" + (f"; outside its compiled segments: {', '.join(out)}" if out else ""))]


def _selected(graph, be) -> list:
    """attention over the keys an indexer selected: only a static store takes several users in one launch (graph/gqa_block.session_step has no route for it)"""
    blocks = {n.block for n in graph.nodes}
    if getattr(be, "kv_static", False) or not {"token_indexer", "attn_gqa"} <= blocks:
        return []
    return [("one attention launch for several users", "a prompt past the indexer's top-k reads selected keys, user by user")]


def _spec(be, head, slots) -> list:
    from kyojin_core.spec import binder, drafter_error
    if not binder.enabled():
        return [("draft head", "speculation is off (KYOJIN_SPEC)")]
    if not head:
        e = drafter_error.get()
        return [("draft head", f"{e['where']}: {e['type']}: {e['message']}" if e else "none bound: none found in the pack or beside it, or it does not fit in memory")]
    multi = getattr(be, "capture_safe_multi", None)
    if slots > 1 and multi is not None and not multi():
        return [("batched verify", "the multi-row step of this graph is not capture-safe")]
    return []


def _arena(graph, be, head, slots, ctx, dev) -> list:
    from kyojin_core.graph import arena
    why = arena.SlotArena(graph, slots, ctx, dev).why_not(be, SimpleNamespace(g=graph)) if arena.enabled() else "off by default on this device (KYOJIN_SLOT_ARENA=1)"
    if not why and head and not arena.spec_enabled():
        why = "a drafting pool keeps the per-set graphs on this device (KYOJIN_SLOT_ARENA=1)"
    return [("slot arena", why)] if why else []


def _gate(graph, be, weights) -> list:
    """the layers graph/gdn_serve runs: states in place, one reflector, gate after the norm. The product form computes its gates inside its rule kernel and the
    functional states have their own gate launch (graph/rec_rows), in every format: nothing is refused there"""
    from kyojin_core.graph.gdn_serve import ba_refusal
    why = {}
    if not be.gdn_inplace:
        return []
    for n in graph.nodes:
        if n.block == "gdn" and int(n.params.get("n_hh", 1)) == 1 and not n.params.get("gate_first"):
            r = ba_refusal(weights(n.weights["b"]), weights(n.weights["a"]))
            if r:
                why[r] = why.get(r, 0) + 1
    return [("fused gdn gate", f"{k} layers, {r}") for r, k in why.items()]


def of_engine(eng) -> list:
    """not_taken() of a warmed engine: a session pool (torch) or a stepper (MLX)"""
    pool = getattr(eng, "pool", None)
    if pool is not None and getattr(pool, "g", None) is not None:
        gs = (pool.sess.get(getattr(eng, "sid", None)) or {}).get("gspec")
        dr = gs.disk_drafter() if gs is not None else None
        return not_taken(pool.g, pool.be, pool.w, head=pool.spec_head is not None or has_head(dr), slots=max(1, pool.max_sessions - 1), ctx=pool.max_ctx, dev=pool.dev,
                         pool_head=pool.spec_head is not None)
    ex = getattr(getattr(eng, "st", None), "ex", None)
    if ex is None:
        return []
    return not_taken(ex.g, ex.be, ex.w, head=has_head(eng.drafter), slots=int(getattr(eng, "batch_slots", 1) or 1), arenas=False,
                     compiled=bool(getattr(eng.st, "compile", True)))


def has_head(dr) -> bool:
    return dr is not None and (getattr(dr, "m", None) is not None or getattr(dr, "head", None) is not None)


def lines(eng) -> list:
    return [f"[kyojin] fast path not taken: {p}: {why}" for p, why in of_engine(eng)]
