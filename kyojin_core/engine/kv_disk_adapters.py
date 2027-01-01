# SPDX-License-Identifier: MIT
"""Backend adapters for the disk KV tier (torch SessionPool, MTP draft head, MLX Stepper) and the shared checkpoint hooks.

Re-exported from kyojin_core.engine.kv_disk so callers and tests keep importing from one module."""
from __future__ import annotations

import time

from kyojin_core.engine.lanes import is_oom
from kyojin_core.engine.runtime_iface import array_device, array_dtype, array_ndim, array_to_device, is_array
from kyojin_core.engine.state_cut import snap_half
from kyojin_core.kv.live import copy_rows

_UNSET = object()

# ------------------------------------------------------------------------------------------------------------------ torch adapter
def torch_dump(sess: dict, n: int, park: bool = False, why: list | None = None):
    """the state of a graph SessionPool session at its marked prompt end (sess["psnap"] = (ids[:n], snapshot)) as a CPU tree, or None.
    Row-counter slots (static / append / packed KV, tag n) come from the live state (rows < n are never rewritten); recurrent (inplace),
    ring / pool / CatKV (refs) and hook slots from the snapshot itself, so the dump is valid after the request decoded past n.
    why (a list): a None adds the reason there."""

    def refuse(reason: str):
        if why is not None:
            why.append(reason)

    ps = sess.get("psnap")
    if not ps or len(ps[0]) != n:
        return refuse("no mark at this row")
    from kyojin_core.spec import state_iface as _SI
    _SI._wait_snap(ps[1])
    live = sess["ex"].state
    out = {}
    for name, sn in ps[1].items():
        st = live.get(name)
        if sn is None or st is None:
            out[name] = None
            continue
        tag = sn[0]
        if st.get("_ring") and tag in ("n", "ring"):                   # a window ring (row = position % cap): the window rows before the mark, by position
            if tag == "n":
                if not _SI.rings_hold({name: st}, sess.get("pos") or 0, n):
                    return refuse("the window ring was written over past the mark")
                sn = _SI._snap_ring(st, n)
                sn = (*sn[:4], *_to_device(list(sn[4:]), "cpu"))   # a layer at a time: a park on a full card never piles every layer's copy on it
            out[name] = ["ring", *sn[1:], int(st["_ring_win"])]
        elif tag == "n":
            d = {k: v for k, v in st.items() if k not in ("spec", "max_ctx", "_kvwin")}   # (the exact window ring is not copied: the pool is whole)
            d["n"] = int(sn[1])
            if "_kvfmt" in d or "_tqfmt" in d:                         # packed / TurboQuant store: whole pages of the rows held, never the capacity
                _cut_pages(d, _SI.growth_of(d))
            elif "kk" in d and "vv" in d:        # static KV [H, cap, D]: the rows of the prefix, stored row-first [n, H, D]
                d["kk"], d["vv"] = d["kk"][:, :n].transpose(0, 1), d["vv"][:, :n].transpose(0, 1)   # (a longer prefix then only appends bytes: pages shared)
                d["_rows_first"] = 1
            elif "_latent" in d:
                base = int(d.get("_base", 0))                           # latent store [cap, ..]: the rows held, never the capacity
                if base and d["n"] < base + d["_swin"]:
                    return refuse("the latent window was shifted past the mark")
                for k in ("k", "ks"):
                    if k in d:
                        d[k] = d[k][:max(1, d["n"] - base)]
            out[name] = ["n", d]
        elif tag == "refs":
            out[name] = ["refs", {k: v for k, v in sn[1].items() if k not in ("spec", "max_ctx")}]
        elif tag == "inplace":
            out[name] = ["inplace", dict(sn[1]), {k: st[k] for k in ("_K", "_hist") if k in st}]
        elif tag == "hook":
            out[name] = ["hook", sn[1] if len(sn) == 3 else None, sn[-1]]
        else:
            return refuse(f"a {tag!r} state cannot be copied")
    try:
        dr = drafter_dump(sess, ps[0], park)
    except Exception as exc:                                           # noqa: BLE001  (no head state = plain decode after a restore, never a lost checkpoint)
        if is_oom(exc):                                                # up to the caller's reserve: a copy without its head is read again from 0
            raise
        dr = None
    if dr is not None:
        out["__dr__"] = dr
    rd = sess["ex"].rope_delta                       # M-RoPE delta (Executor.rope_delta): diagnostic only, never restored
    if rd:                                                             # (each request sets it from its own virtual ids + spans)
        out["__diag__"] = {"rope_delta": int(rd)}
    return out


def _cut_pages(d: dict, growth) -> None:
    """slice the row buffers of a paged store (growth: state_iface.growth_of -> (row axis, keys, ..)) to whole pages of its d["n"] rows, one at least;
    views, the copy to host or disk takes only them. The restore sizes its buffers by n."""
    from kyojin_core.kv.live import PAGE, page_ceil
    if growth is None:
        return
    axis, keys = growth[:2]
    rows = page_ceil(max(1, d["n"]), int(d.get("_kvpage") or PAGE))
    for k in keys:
        if k in d:
            d[k] = d[k][(slice(None),) * axis + (slice(0, rows),)]


def torch_restore(sess: dict, tree, ids, n: int, device=None) -> bool:
    """put a torch_dump tree back into a (fresh or kept) session: state == ids[:n], pos = n, psnap marked; False = not restorable (the
    session is then reset and the caller prefills from 0). Row-counter slots go through state_iface.clone_prefix (it sizes the buffers
    past n), the others through state_iface.restore_prefix (the same code a RAM prompt-end restore runs)."""
    from kyojin_core.graph.sessions import drop_tap_rows
    from kyojin_core.spec import state_iface as SI
    states = sess["ex"].state
    tree = dict(tree)
    tree.pop("__diag__", None)
    tree.pop("__sess__", None)                                         # files of 1db4855d..53f0ab0d: their rope_delta is ignored too
    tree.pop("__dr__", None)                                           # the draft head: pool_restore rebuilds it (drafter_restore)
    if set(tree) != set(states):
        return False
    SI.reset_states(states)
    for k in ("psnap", "base_psnap", "dr", "park_rows"):
        sess.pop(k, None)
    drop_tap_rows(sess)                                                # whatever follows (restored or not), the kept tap rows are not its own
    dev = _session_device(states) or device                            # a fresh session holds no tensor yet: the pool's device (else the tree stayed on the CPU)
    ok, snaps, fix = True, {}, {}
    try:
        for name, ent in tree.items():
            dst = states[name]
            if ent is None or dst is None:
                snaps[name] = None
                continue
            if not isinstance(dst, dict):
                ok = False
                break
            spec = {k: dst[k] for k in ("spec", "max_ctx") if k in dst}
            tag = ent[0]
            if tag == "n":
                body = dict(ent[1])
                if body.pop("_rows_first", None):
                    body["kk"], body["vv"] = body["kk"].transpose(0, 1), body["vv"].transpose(0, 1)
                if _rows_in_place(dst, body, n):                               # the session's own buffers (captured CUDA graphs point at them)
                    snaps[name] = ("n", n)
                    continue
                if not _restore_n(dst, {**spec, **body}, n, dev):
                    ok = False
                    break
                snaps[name] = ("n", n)
                continue
            ent = _to_device(ent, dev) if dev is not None else ent
            if tag == "ring":
                k, cap = ent[4], int(ent[3])
                if int(dst.get("_ring") or 0) != cap or not SI._ring_fits(dst, ent[:6]):     # else the session's own buffers, as above
                    kk_new, vv_new = (k.new_zeros((k.shape[0], cap, *k.shape[2:])) for _ in range(2))
                    dst["kk"], dst["vv"] = kk_new, vv_new
                dst["_ring"], dst["_ring_win"] = cap, int(ent[6])
                snaps[name] = tuple(ent[:6])
            elif tag == "refs":
                snaps[name] = ("refs", {**spec, **ent[1]})
            elif tag == "inplace":
                snaps[name] = ("inplace", ent[1])
                fix[name] = ent[2]
            else:
                snaps[name] = ("hook", ent[1], ent[2])
        if ok and SI.restore_prefix(states, snaps):
            for name, extra in fix.items():
                st = states[name]
                if "_K" in extra:
                    st["_K"] = int(extra["_K"])
                if "_hist" in extra:
                    st["_hist"] = int(st["rec"].shape[1]) if is_array(st.get("rec")) else 1
            sess["pos"], sess["logits"] = n, None
            SI.mark_prefix(sess, list(ids[:n]))
            return True
    except BaseException:
        snaps.clear()
        fix.clear()
        _clear_restored(states)
        sess["pos"], sess["logits"] = 0, None
        raise
    snaps.clear()
    fix.clear()
    _clear_restored(states)
    SI.reset_states(states)
    sess["pos"], sess["logits"] = 0, None
    return False


_ROWS = ("kk", "vv", "sk", "sv")
_SLOT_KEEP = ("spec", "max_ctx", "_win_rows")


def _clear_restored(states: dict) -> None:
    """Release every device tensor held by partially restored slots on failure/OOM, leaving only fresh slot metadata (`spec`, `max_ctx`, `_win_rows`)
    so neither GPU tensors leak nor half-mutated PackedKV/TqKV/AppendKV dicts break `SI.reset_states()`."""
    for st in states.values():
        if isinstance(st, dict):
            keep = {k: st[k] for k in _SLOT_KEEP if k in st}
            st.clear()
            st.update(keep)


def _alloc_copy_rows(src, cap: int, n: int, axis: int, dev, fill=0):
    """Allocate a fresh buffer on `dev` with `cap` rows on `axis` and copy host `src[:n]` straight in (single device allocation)."""
    shape = list(src.shape)
    shape[axis] = int(cap)
    target = dev if dev is not None else array_device(src)
    out = src.new_zeros(tuple(shape), device=target)
    if fill:
        out.fill_(fill)
    m = min(int(n), int(src.shape[axis]))
    if m > 0:
        copy_rows(out, src, m, axis=axis)
    return out


def _own_on_device(v, dev):
    if is_array(v):
        out = array_to_device(v, dev) if dev is not None else v
        return out.clone() if (out is v and hasattr(out, "clone")) else out
    if isinstance(v, dict):
        return {k: _own_on_device(x, dev) for k, x in v.items()}
    if type(v) in (list, tuple):
        return type(v)(_own_on_device(x, dev) for x in v)
    return v


def _restore_n(dst: dict, src: dict, n: int, dev) -> bool:
    """Direct H2D single-alloc restore for a `tag == "n"` slot: stages all new tensors in a local dict and swaps into `dst` atomically once every
    key succeeds (so a mid-layer OOM never leaves a half-mutated slot or leaks tensors)."""
    from kyojin_core.spec import state_iface as SI
    if not SI._has_content(src):
        return True
    kind = SI._kind_of(src)
    kname = getattr(kind, "name", None)
    if (kname == "static_kv" or ("kk" in src and "vv" in src and "n" in src and "_kvfmt" not in src)) and not src.get("_ring"):
        kk = src["kk"]
        if int(src["n"]) < n or kk.shape[1] < n:
            return False
        from kyojin_core.kv.live import lane_cap
        cap = lane_cap(n + 1, 0, dst.get("max_ctx"))
        staged = {k: _alloc_copy_rows(src[k], cap, n, 1, dev) for k in ("kk", "vv")}
        staged["n"] = int(n)
        keep = {k: v for k, v in dst.items() if k in ("spec", "max_ctx") or (k.startswith("_") and k not in ("_ring", "_ring_win", "_ring_hi") and not is_array(v))}
        dst.clear()
        dst.update(keep)
        dst.update(staged)
        return True
    if (kname in ("tq_kv", "packed_kv", "append_kv") or "_tqfmt" in src or ("_kvfmt" in src and "n" in src)
            or ("k" in src and "n" in src and "ring" not in src)):
        if int(src["n"]) < n or (src.get("_base") and n < src["_base"] + src["_swin"]):
            return False
        got = SI.growth_of(src)
        axis = got[0] if (got is not None and got[3] is None and got[2] == 1) else None
        grow_keys = set(got[1]) if axis is not None else ()
        if axis is not None:
            if "_tqfmt" in src or "_kvpage" in src:
                from kyojin_core.kv.live import PAGE, page_ceil
                cap = page_ceil(n + 1, int(src.get("_kvpage") or PAGE))
            elif "_latent" in src:
                from kyojin_core.graph.mla_state import cap_bucket
                cap = cap_bucket(n + 1)
            else:
                from kyojin_core.kv.live import lane_cap
                cap = lane_cap(n + 1, 0, dst.get("max_ctx") or src.get("max_ctx"))
        staged = {}
        for k, v in src.items():
            if k == "spec":
                continue
            if axis is not None and k in grow_keys and is_array(v):
                fill = 1 if k == "ks" and "_q8" in src else 0
                staged[k] = _alloc_copy_rows(v, cap, n, axis, dev, fill=fill)
            else:
                staged[k] = _own_on_device(v, dev)
        staged["n"] = int(n)
        keep = {k: dst[k] for k in ("spec", "max_ctx", "_kvwin") if k in dst}
        dst.clear()
        dst.update(keep)
        dst.update(staged)
        _lose_window(dst, n)
        return True
    src_dev = _to_device(src, dev) if dev is not None else src
    staged = {k: v for k, v in dst.items() if k in ("spec", "max_ctx") or (k.startswith("_") and not is_array(v))}
    if not SI.clone_prefix({"_": src_dev}, {"_": staged}, n, src_pos=n):
        return False
    dst.clear()
    dst.update(staged)
    return True


def _rows_in_place(dst: dict, src: dict, n: int) -> bool:
    """copy the first n rows of a row-counter KV checkpoint (static {kk, vv, n} [H, cap, D] / packed {kk, vv, sk, sv, ...} [1, cap, W]) INTO the
    session's own buffers, as the RAM path does (it only moves n): a captured CUDA graph (backends/cuda/graph_decode) replays on those very
    tensors and recaptures only when a capacity changes, so swapping them for new tensors of the same capacity made it read stale rows (RTX
    Q27: disk-restored text != cold from the 2nd token). False = the buffers cannot take the rows (missing, other dtype / layout / format,
    too small): the caller allocates (clone_prefix), and the new capacity recaptures."""
    keys = [k for k, v in src.items() if is_array(v)]
    if not keys or any(k not in _ROWS for k in keys):
        return False
    for k in keys:
        d, t = dst.get(k), src[k]
        if not is_array(d) or array_dtype(d) != array_dtype(t) or array_ndim(d) != array_ndim(t) or array_ndim(d) < 2 or d.shape[0] != t.shape[0] \
                or tuple(d.shape[2:]) != tuple(t.shape[2:]) or d.shape[1] < n or t.shape[1] < n:
            return False
    meta = {k: v for k, v in src.items() if k not in keys and k not in ("n", "spec", "max_ctx")}
    if any(k in dst and _norm(dst[k]) != _norm(v) for k, v in meta.items()):
        return False                                                   # another KV format (bits / page) in the live buffers
    for k in keys:
        copy_rows(dst[k], src[k], n)
    dst.update(meta)
    dst["n"] = int(n)
    _lose_window(dst, n)
    return True


def _lose_window(dst: dict, n: int) -> None:
    if "_kvwin" in dst:                                                # the exact window ring of this session never saw the restored rows
        from kyojin_core.kv import kvwin
        kvwin.lose(dst, int(n))


def _norm(v):
    return tuple(_norm(x) for x in v) if isinstance(v, (list, tuple)) else v


def _session_device(states):
    for st in states.values():
        if isinstance(st, dict):
            for v in st.values():
                if is_array(v) and array_device(v) is not None:
                    return array_device(v)
    return None


def _to_device(x, dev):
    if is_array(x):
        return array_to_device(x, dev)
    if isinstance(x, dict):
        return {k: _to_device(v, dev) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_to_device(v, dev) for v in x)
    return x


# ------------------------------------------------------------------------------------------------------------------ draft head (MTP) state
def _session_drafter(sess: dict):
    gs = sess.get("gspec")
    return sess.get("dr") or (gs.disk_drafter() if gs is not None else None)


def _plain(x):
    """the codec-safe part of a head state tree: tensors, numbers, strings, containers (other objects are dropped)"""
    if x is None or isinstance(x, (bool, int, float, str)) or is_array(x):
        return x
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items() if isinstance(k, (str, int)) and _plain(v) is not _DROP}
    if isinstance(x, (list, tuple)):
        vals = [_plain(v) for v in x]
        return _DROP if any(v is _DROP for v in vals) else type(x)(vals)
    return _DROP


_DROP = object()


def _has_key(t, key) -> bool:
    if isinstance(t, dict):
        return key in t or any(_has_key(v, key) for v in t.values())
    if isinstance(t, (list, tuple)):
        return any(_has_key(v, key) for v in t)
    return False


def drafter_dump(sess: dict, prefix, park: bool = False) -> dict | None:
    """the draft head's state at the session's prompt mark n = len(prefix): its KV rows [0, n - 1) and the trunk hidden state h_{n-1} it saved
    at the mark (PackMTPDrafter.mark_prefix), i.e. exactly what clone_from copies on a RAM hit. None when the session has no drafter, or the
    drafter could not continue from n (no mark, rows not committed): the restore then decodes without speculation, as before."""
    n = len(prefix)
    dr = _session_drafter(sess)
    if park and dr is not None and dr.park_dump is not None:
        return dr.park_dump(list(prefix))
    if dr is None or not dr.disk_dumpable or int(getattr(dr, "hb", 0) or 0):
        return None
    if not dr.can_reuse_prefix_exact(list(prefix) + [0], n) or int(dr.mv) < n - 1:
        return None
    qsa_tail = None
    if "qsa" in dr.m.state:
        qs = dr.m.state["qsa"]
        if int(dr.mv) != n - 1 or int(qs.get("n", -1)) != n - 1:
            qsa_tail = dr._qsa_snap_at(list(prefix) + [0], n)
            if qsa_tail is None:
                return None
    nk = n - 1
    st = {}
    for name, sub in dr.m.state.items():
        if name == "kv" and isinstance(sub, dict) and "kpool" not in dr.m.state:
            sub = dict(sub)
            for k in ("kk", "vv", "sk", "sv"):                       # [X, rows, Y]: rows [0, n - 1)
                if is_array(sub.get(k)) and array_ndim(sub[k]) >= 2 and sub[k].shape[1] >= nk:
                    sub[k] = sub[k][:, :nk]
            for k in ("k", "v", "pos"):                              # append store [rows, ...]
                if is_array(sub.get(k)) and sub[k].shape[0] >= nk:
                    sub[k] = sub[k][:nk]
            if "n" in sub:
                sub["n"] = nk
        elif name == "qsa" and isinstance(sub, dict):
            sub = {k: v for k, v in sub.items() if not (isinstance(k, str) and k.startswith("_"))}
            if qsa_tail is not None:
                sub["tail_k"] = qsa_tail
            if is_array(sub.get("blk_k")) and is_array(sub.get("tail_k")) and int(sub["tail_k"].shape[0]) > 0:
                full = nk // int(sub["tail_k"].shape[0]) + 1
                if int(sub["blk_k"].shape[0]) > full:
                    sub["blk_k"] = sub["blk_k"][:full]
            sub["n"] = nk
        sub = _plain(sub)
        if sub is not _DROP:
            st[name] = sub
    h = dr._h_at(list(prefix) + [0], n)
    return {"state": st, "h": h.clone(), "n": n, "depth": int(dr.depth)}


def drafter_restore(sess: dict, pool, payload: dict, ids, n: int) -> bool:
    """rebuild the session's draft head at n from a drafter_dump payload through the head's own clone_from (a stand-in source of the same
    class holds the decoded state), into the decoder's drafter (the solo path) or a new one in sess['dr'] (BatchGraphEngine._init_slot_dr then
    reuses it as a RAM-kept drafter). False = not rebuilt (the request decodes without speculation)."""
    import types
    ctx = "ctx" in payload                                             # a host-parked context store (park_dump): any cut up to its length
    if not ctx and int(payload.get("n", -1)) != n:
        return False
    gs = sess.get("gspec")
    target = gs.disk_drafter() if gs is not None else None
    if target is None:
        head = pool.spec_head
        if head is None:
            return False
        target = head[0]()
    if ctx:
        if target.park_load is None or not target.park_load(payload, ids, n):
            return False
        if gs is not None and target is gs.disk_drafter():
            gs._hb = int(getattr(target, "hb", 0) or 0)                # synced with restored head frame
        else:
            sess["dr"] = target
        return True
    if not target.disk_dumpable:
        return False
    dev = target.dev
    cls = type(target)
    src = cls.__new__(cls)
    src.__dict__.update({k: v for k, v in vars(target).items()
                         if k not in ("m", "ids", "pend", "mv", "_anchor", "_marks", "hb", "_taps", "_mtaps", "_qsnaps")})
    state = _to_device(payload["state"], dev) if dev not in (None, "cpu") else payload["state"]
    h = array_to_device(payload["h"], dev) if dev not in (None, "cpu") else payload["h"]
    src.m = types.SimpleNamespace(state=state)
    src.ids, src.pend, src.mv, src._anchor = list(ids[:n]), [], n - 1, True
    src.hb, src._taps, src._mtaps, src._qsnaps = 0, [], {}, {}
    src._marks = {n: (list(ids[:n]), h)}
    if not target.clone_from(src, list(ids), n):
        return False
    if gs is not None and target is gs.disk_drafter():
        gs._hb = int(getattr(target, "hb", 0) or 0)
    else:
        sess["dr"] = target
    return True


def pool_written(pool, sid: int) -> None:
    """a state was written into the session from outside its decoder (disk / slot restore): the decoder must reset it before a cold prompt
    (GraphSpec / greedy decoders skip that reset while they believe the state is still the fresh one they never used). The M-RoPE delta
    (Executor.rope_delta) is NOT touched: the next request sets it from its own prompt."""
    gs = pool.decoder(sid)
    if gs is not None:
        gs._used = True


def save_checkpoint(disk, ids, n: int, dump, log=None, on_error=None, end: bool = False, force_tail: bool = False) -> bool:
    """The one checkpoint save of every engine: ids[:n] to disk unless the tier holds it already. dump() -> (tree, extras) of the engine's
    state after exactly ids[:n] (None: this state cannot be dumped), called only when a file may be written. Never raises: a failure is
    counted (disk.stats errors, then on_error(exc)) and logged. True = the checkpoint is queued / written."""
    try:
        if disk.has(ids, n):
            return False
        wants = getattr(disk, "wants", None)
        if wants is not None and not wants(ids, n, end=end, force_tail=force_tail):
            return False
        got = dump()
        kw = {}
        if end:
            kw["end"] = True
        if force_tail:
            kw["force_tail"] = True
        return False if got is None or got[0] is None else disk.save(ids, n, got[0], got[1], **kw)
    except Exception as e:                                             # noqa: BLE001
        disk.stats["errors"] += 1
        if on_error is not None:
            on_error(e)
        (log or disk.log)(f"kv-disk: checkpoint at {n} failed ({type(e).__name__}: {str(e)[:100]})")
        return False


def _count(stats, key: str, k: int = 1) -> None:
    if stats is not None:
        stats[key] = stats.get(key, 0) + k


def end_of_request(disk, ids, dump, stats=None, log=None, force_tail: bool = False) -> bool:
    """The one request-end hook of every engine: once the reply is out (off the TTFT / prefill path), checkpoint the request's ONE prompt mark
    ids (the deepest marked / chunk-aligned prefix whose state the engine already holds: torch psnap, MLX disk_pending) through save_checkpoint.
    dump() -> (tree, extras) of the state after exactly ids. stats = the engine's counters: kv_disk_saved (+1 per queued file), kv_disk_failed
    (+1 per failure). force_tail=True enables the short `tail` delta (eviction / idle / shutdown leaf flushes). No disk or no mark: nothing. Never raises."""
    if disk is None or not ids:
        return False

    ok = save_checkpoint(disk, ids, len(ids), dump, log=log, on_error=lambda e: _count(stats, "kv_disk_failed"), end=True, force_tail=force_tail)
    if ok:
        _count(stats, "kv_disk_saved")
    return ok


def restore_deeper(disk, ids, reached: int, apply, *, align: int = 1, template=None, on_error=None, stats=None):
    """The one disk-restore walk of every engine, at admission AFTER the RAM reuse (`reached` = the prefix the state really holds now): the
    checkpoints of ids deeper than `reached`, longest first; one whose length is not a multiple of `align` (the restored prefix must run the
    same chunks as a cold prefill) or that does not load is skipped for the next shorter one. apply(tree, extras, n) -> bool writes the first
    loaded one into the engine's state (False: the state refused it -> 0). A raise anywhere -> on_error(exc) (the engine resets its state) -> 0.
    template: decode template of disk.load, or a zero-argument callable giving it (built once, at the first load).
    stats = the engine's counters: kv_disk_hit (+1) and kv_disk_hit_tokens (+n - reached) per applied checkpoint, kv_disk_failed (+1) per
    refused or failed restore.
    Returns (new prefix length, the checkpoint's extras): (reached, None) when the disk has nothing better."""
    try:
        top, tpl = None, _UNSET
        while True:
            n = disk.peek(ids, above=reached, below=top)
            if not n:
                return reached, None
            if n % align == 0 or (getattr(disk, "is_end", None) is not None and disk.is_end(ids, n)):   # a prompt-end mark restores at its own length
                if tpl is _UNSET:
                    tpl = template() if callable(template) else template
                got = disk.load(ids, n, template=tpl)
                if got is not None:
                    if not apply(got[0], got[1], n):
                        _count(stats, "kv_disk_failed")
                        return 0, None
                    _count(stats, "kv_disk_hit")
                    _count(stats, "kv_disk_hit_tokens", n - reached)
                    return n, got[1]
            top = n
    except Exception as e:                                             # noqa: BLE001  (a disk problem costs a prefill, never the request)
        _count(stats, "kv_disk_failed")
        if on_error is not None:
            on_error(e)
        return 0, None


def restore_checkpoint(disk, ids, reached: int, write, reset, *, align: int = 1, template=None, stats=None, log=None, room=None) -> tuple:
    """restore_deeper into one engine state, every engine: write(tree, extras, n) -> bool puts the checkpoint into the state, reset() empties it after a
    raise. Timed (stats kv_disk_restore_s), counted and logged here. Returns (new prefix length, extras); (reached, None) without a disk tier.
    room: gives device memory back; a restore that ran out of it runs again after room(), once (put_back: a tier's entry is ready to be loaded again;
    discard: one that failed for another reason than memory is not kept)."""
    if disk is None:
        return reached, None
    log, t0, label = log or disk.log, time.perf_counter(), getattr(disk, "label", "kv-disk")
    put_back, retry = getattr(disk, "put_back", lambda: None), []     # retry: per failure, may it run again

    def apply(tree, extras, n) -> bool:
        t1 = time.perf_counter()
        if not write(tree, extras, n):
            return False
        t2 = time.perf_counter()
        _count(stats, "kv_disk_restore_s", t2 - t0)
        log(f"{label}: restored {n} of {len(ids)} tokens: read+decode {t1 - t0:.2f}s (prefetched reads are free), state restore {t2 - t1:.2f}s; {len(ids) - n} rows left to prefill")
        return True

    def failed(e) -> None:
        disk.stats["errors"] = disk.stats.get("errors", 0) + 1
        retry.append(room is not None and not retry and is_oom(e))
        if not is_oom(e):
            getattr(disk, "discard", lambda: None)()
        log(f"{label}: restore failed ({type(e).__name__}: {str(e)[:100]}); " + ("memory given back, run again" if retry[-1] else "full prefill"))
        reset()

    walk = lambda: restore_deeper(disk, ids, reached, apply, align=align, template=template, on_error=failed, stats=stats)
    got = walk()
    if retry and retry[0]:                                             # out of the handler: the error holds nothing any more
        put_back()
        room()
        got = walk()
        if got[0] <= reached:                                          # nothing applied, and the state was reset: it holds no prefix any more
            got = 0, None
        if len(retry) > 1:                                             # no room either way: the copy serves a later request
            put_back()
    return got


def pool_restore(disk, pool, sid: int, ids, reached: int, log=None, rope_delta: int | None = None, stats=None, room=None) -> int:
    """engine hook at admission, AFTER the RAM reuse: `reached` = the prefix the session really holds now. Loads a deeper checkpoint when
    the disk has one (restore_deeper); returns the new prefix length (reached when nothing better; 0 after a failed restore, the session being reset).
    rope_delta: the M-RoPE delta the restoring request computes; a different delta in the file is logged (diagnostic: the request's delta
    is the one used, the engine sets it). stats: the engine counters restore_deeper keeps. room: restore_checkpoint's."""
    if disk is None or sid not in pool.sess:
        return reached

    def write(tree, _extras, n) -> bool:
        fd = int(((tree or {}).get("__diag__") or {}).get("rope_delta", 0))
        if rope_delta is not None and fd != int(rope_delta):
            disk.stats["rope_mismatch"] = disk.stats.get("rope_mismatch", 0) + 1
            (log or disk.log)(f"kv-disk: rope delta mismatch at {n}: file {fd}, request {int(rope_delta)} (the request's delta is used)")
        if not torch_restore(pool.sess[sid], tree, ids, n, device=pool.dev):
            return False
        if (restored := getattr(disk, "restored", None)) is not None:
            restored(pool.sess[sid], ids, n, pool.dev)
        pool_written(pool, sid)
        dr = (tree or {}).get("__dr__")
        if dr is not None:
            try:
                ok = drafter_restore(pool.sess[sid], pool, dr, ids, n)
            except Exception as e:                                     # noqa: BLE001
                ok, why = False, f"{type(e).__name__}: {str(e)[:80]}"
            else:
                why = "the head refused the checkpoint"
            disk.stats["drafter_restored" if ok else "drafter_lost"] = disk.stats.get("drafter_restored" if ok else "drafter_lost", 0) + 1
            if not ok and disk.stats["drafter_lost"] == 1:
                (log or disk.log)(f"{getattr(disk, 'label', 'kv-disk')}: draft head not restored at {n} ({why}): the conversation is restored; "
                                  "it drafts only if a head can start without that saved context")
        return True

    def reset() -> None:
        try:
            from kyojin_core.spec import state_iface as SI
            SI.reset_states(pool.sess[sid]["ex"].state)
            pool.sess[sid]["pos"], pool.sess[sid]["logits"] = 0, None
            for k in ("psnap", "base_psnap", "dr"):
                pool.sess[sid].pop(k, None)
            from kyojin_core.graph.sessions import drop_tap_rows
            drop_tap_rows(pool.sess[sid])
        except Exception:                                              # noqa: BLE001
            pass

    return restore_checkpoint(disk, ids, reached, write, reset, stats=stats, log=log, room=room)[0]


def mlx_dump(snapshot, tap_tail=None):
    """an MLX Stepper snapshot ((state_snap, n), see backends/mlx_stepper.py) -> tree (arrays stay mx.array: immutable values)"""
    if snap_half(snapshot):                                            # a file has no half-read mark: it would come back as a whole state
        return None, None
    state_snap, n = snapshot[:2]                                       # (the cuts of a live state are not written: a file is one row)
    tree = {"state": {k: [kind, val] for k, (kind, val) in state_snap.items()}, "n": int(n)}
    return tree, tap_tail


def mlx_restore(tree):
    """tree -> Stepper snapshot (Stepper.restore rebuilds the state objects over its own weight / kernel members)"""
    return {k: (kind, val) for k, (kind, val) in tree["state"].items()}, int(tree["n"])


def mlx_template(empty_snapshot):
    """the decode template of an MLX tree: the empty snapshot laid out like mlx_dump's tree"""
    if empty_snapshot is None:
        return None
    return mlx_dump(empty_snapshot)[0]
