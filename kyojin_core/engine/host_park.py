# SPDX-License-Identifier: MIT
"""The conversation a session is about to lose, kept in host RAM: a kept session evicted (more conversations than sessions, or device memory wanted back),
or a pool with no session to spare (one slot: one KV, sized to the served context) before another client's prompt overwrites it. That client's next turn
copies it back instead of reading everything again. Same state trees and same restore walk as the disk tier (engine/kv_disk_adapters); A loaded entry stays (other clients of the same prefix load it too): the budget drops the least recently used."""
from __future__ import annotations

import os
import time

from kyojin_core.engine.kv_disk_adapters import _session_drafter, _to_device, torch_dump
from kyojin_core.engine.lanes import is_oom
from kyojin_core.engine.prefix_cache import common_prefix
from kyojin_core.engine.restore_cost import RestoreCost
from kyojin_core.engine.runtime_iface import is_array

RAM_SHARE = 0.6                     # the parked copies stay under this share of the host RAM available above the floor
KEEP = 1024                         # conversations parked at most: the byte budget above is the real bound
FLOOR_FRAC = 8                      # unified-memory floor (1 / FLOOR_FRAC of RAM); capped at DISCRETE_FLOOR_CAP on discrete GPUs
DISCRETE_FLOOR_CAP = 6 << 30        # 6 GiB host reserve on discrete GPUs (avoid stranding 16 GiB on a 128 GiB shared host)
TRIM_EVERY_S = 2.0                  # took the last of it got the server killed by the host's RAM watchdog, and on unified memory the KV shares the pool)


def _is_unified(total: int = 0) -> bool:
    """True on unified-memory machines (or when torch reports no discrete accelerator, e.g. Apple Silicon / MLX)."""
    try:
        from kyojin_core.engine.runtime_iface import get_runtime
        rt = get_runtime("torch")
        return not rt.accel() or bool(rt.shares_host_memory())
    except Exception:                                               # noqa: BLE001
        return True


def _ram_info(unified: bool | None = None) -> tuple[int, int, int] | None:
    """(available, total, floor) in bytes from _host_mem, or None when unavailable."""
    from kyojin_core.graph.sessions import _host_mem
    mem = _host_mem()
    if not mem:
        return None
    available, total = int(mem[0]), int(mem[1])
    is_u = _is_unified(total) if unified is None else bool(unified)
    floor = total // FLOOR_FRAC if is_u else min(total // FLOOR_FRAC, DISCRETE_FLOOR_CAP)
    return available, total, floor


def _ram_free(unified: bool | None = None) -> int:
    """bytes of host RAM a park may count on: what is available above the floor (negative: the host is that far under it), else (no such count on
    this system) a sixteenth of what is installed (that count never falls as the park grows: it settles at 1.5 x it)"""
    info = _ram_info(unified)
    if info is None:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 16
    available, _, floor = info
    return available - floor


_SCALARS = (int, float, str, bytes, type(None))   # never arrays (bool is an int): a drafter's saved prefixes hold one token id each, and is_array
                                                  # asks every backend runtime (523K ids: 743 s of a park)


def _arrays(x):
    if isinstance(x, _SCALARS):
        return
    if is_array(x):
        yield x
    elif isinstance(x, (dict, list, tuple)):
        for v in (x.values() if isinstance(x, dict) else x):
            yield from _arrays(v)


def _owner(x, seen: dict):
    """the array of `seen` that x is the leading block of (the index or draft head rows of an earlier mark), else x itself, noted there"""
    if not hasattr(x, "data_ptr") or not x.numel():
        return x
    alike = seen.setdefault((x.data_ptr(), str(x.device), x.dtype, x.stride()), [])
    y = next((y for y in alike if all(a <= b for a, b in zip(x.shape, y.shape))), None)
    if y is None:
        alike.append(y := x)
    return y


def _parts(marks) -> dict:
    """{row of the mark: {array: its bytes}} of the trees of `marks` (deepest first)"""
    seen: dict = {}
    return {m: {id(o): o.numel() * o.element_size() for a in _arrays(t) for o in (_owner(a, seen),)} for m, t in marks}


def _size(marks, parts: dict) -> int:
    """bytes `marks` own together: what they share counts once"""
    own: dict = {}
    for m, _ in marks:
        own.update(parts[m])
    return sum(own.values())


def _fewer(marks):
    """`marks` (deepest first, more than FEWEST) without the one whose loss costs the smallest re-read, by the rule of a live session
    (state_iface._keep_spread): the two deepest and the shortest (the system lead every client shares) stay"""
    from kyojin_core.spec.state_iface import _keep_spread
    kept = {len(e[0]) for e in _keep_spread([(range(m), t) for m, t in reversed(marks)], len(marks) - 1)}
    return [e for e in marks if e[0] in kept]


def _worth_keeping(marks, parts: dict, least: int):
    """the marks of one parked conversation (deepest first). The deepest always. An earlier one when it is `least` tokens or more past the mark
    before it (or past 0; less is read again faster than its copy is worth) or owns no byte; together at most what the marks of a live session may
    own, and as many"""
    from kyojin_core.spec.state_iface import lead_snaps_max, lead_snaps_mb
    kept, top = [], marks[0]
    for m, t in reversed(marks[1:]):
        if m - (kept[-1][0] if kept else 0) >= least or parts[m].keys() <= parts[top[0]].keys():
            kept.append((m, t))
    marks, cap = [top, *reversed(kept)], _size([top], parts) + lead_snaps_mb() * 1e6
    while len(marks) > FEWEST and (len(marks) > 1 + lead_snaps_max() or _size(marks, parts) > cap):
        marks = _fewer(marks)
    return marks


def _copy(x, done: dict, seen: dict):
    """the tree in host memory, its arrays never views of the live state; one shared by several trees is copied once (done), and one that is the
    leading block of another (seen) is a view of that copy"""
    if isinstance(x, _SCALARS):
        return x
    if is_array(x):
        if id(x) not in done and (whole := _owner(x, seen)) is not x:
            done[id(x)] = _copy(whole, done, seen)[tuple(slice(0, n) for n in x.shape)]
        if id(x) not in done:
            from kyojin_core.backends.host_copy import own_host             # imported late: the engine tier loads no framework
            host = _to_device(x, "cpu")
            done[id(x)] = own_host(host) if host is x or str(x.device) == "cpu" else host
        return done[id(x)]
    if isinstance(x, dict):
        return {k: _copy(v, done, seen) for k, v in x.items()}
    return type(x)(_copy(v, done, seen) for v in x) if isinstance(x, (list, tuple)) else x


FEWEST = 3                          # marks a parked conversation keeps whatever room is left (the two deepest and the lead). The others go before any conversation does
SPARE_ROWS = 4096                   # a parked KV buffer is allocated in steps of this many rows: the next turns append to it in place (untouched pages cost nothing)
OOM_ROW_CHUNK = SPARE_ROWS // 4     # rows per device temporary when a full card refuses a row-first copy of a 2-D store


def _rows_leaves(tree: dict):
    """((slot, key), array [rows, ...]) of every append-only row-counter KV of the tree (kv_disk_adapters.torch_dump): the static KV stored row-first,
    and a latent store whose origin never moved (a slid one is copied whole: its rows change place)"""
    for name, ent in tree.items():
        if name.startswith("__") or ent is None or ent[0] != "n":
            continue
        body = ent[1]
        keys = ("kk", "vv") if body.get("_rows_first") else ("k", "ks") if "_latent" in body and not body.get("_base") else ()
        for key in keys:
            if key in body:
                yield (name, key), body[key]


def _append_rows(src, old, keep: int):
    """(host buffer, its first len(src) rows = the copy of src, the rows it already held). `old`: the buffer of an earlier park of this conversation,
    its first `keep` rows still the session's rows: only the ones past them are read from the card, in place while the buffer has room."""
    from kyojin_core.backends.host_copy import into
    rows = int(src.shape[0])
    if old is None or old.dtype != src.dtype or old.shape[1:] != src.shape[1:]:
        old, keep = None, 0
    keep = min(keep, rows, 0 if old is None else int(old.shape[0]))
    buf = old
    # rows [0, _filled) may be read by a parked entry or a session that restored it: a conversation that diverged below them writes a copy
    if buf is None or buf.shape[0] < rows or (rows > keep and keep < getattr(buf, "_filled", 0)):
        buf = src.new_empty(((rows // SPARE_ROWS + 1) * SPARE_ROWS, *src.shape[1:]), device="cpu")
        if keep:
            into(buf[:keep], old[:keep])
    if rows > keep:
        try:
            into(buf[keep:rows], _to_device(src[keep:rows], "cpu"))
        except Exception as exc:                                       # noqa: BLE001
            if not is_oom(exc) or src.ndim < 2:
                raise
            if src.ndim > 2:
                for h in range(src.shape[1]):                          # a full card: a row-first view needs a card temporary, one head's rows do not
                    into(buf[keep:rows, h], _to_device(src[keep:rows, h], "cpu"))
            else:
                for a in range(keep, rows, OOM_ROW_CHUNK):             # a latent store [rows, width]: a few rows at a time
                    b = min(rows, a + OOM_ROW_CHUNK)
                    into(buf[a:b], _to_device(src[a:b], "cpu"))
    buf._filled = max(getattr(buf, "_filled", 0), rows)
    return buf, buf[:rows], keep


def held_marks(sess: dict, ids, why: list | None = None):
    """([(row, tree), ...] deepest first, the tokens of the deepest, by_row) of what the session holds, None = nothing to keep. Row-counter states alone:
    every row read, reply included, and that one tree serves any shorter prefix too (by_row); a recurrent / ring slot or a draft head: the prompt-end mark
    and the turn cuts before it, the rows they can be rebuilt at. A mark that cannot be copied any more (a ring written over) is passed over for the next
    one: the durable copy of the prompt end (state_iface.mark_prefix), else an earlier cut. The trees share the row-counter slots of the deepest one.
    why (a list): [(row, reason)] of the marks passed over."""
    ps = sess.get("psnap")
    leads = [e for e in reversed(sess.get("lead_snaps") or ()) if e and e[0]]
    top = ps or max(leads, key=lambda e: len(e[0]), default=None)
    if not top:
        return None
    why = [] if why is None else why

    def dump(mark, rows):
        said: list = []
        tree = torch_dump({**sess, "psnap": (list(mark[0]), mark[1])}, rows, park=True, why=said)
        if tree is None:
            why.append((rows, said[0] if said else "a state that cannot be copied"))
        return tree

    live, pos = sess["ex"].state, int(sess.get("pos") or 0)
    if ps and _session_drafter(sess) is None and all(sn is None or (sn[0] == "n" and not live[k].get("_ring")) for k, sn in ps[1].items()):
        read = list(ids[:min(len(ids), pos)])
        if read and (tree := dump((read, {k: None if sn is None else ("n", len(read)) for k, sn in ps[1].items()}), len(read))) is not None:
            return [(len(read), tree)], read, True
    ref = list(ps[0]) if ps else list(ids)
    marks = [ps] if ps else []
    marks += [e for e in leads if len(e[0]) <= len(ref) and list(e[0]) == ref[:len(e[0])] and (ps or len(e[0]) <= pos)]    # (no prompt end: only rows the state reached)
    out = []
    for m in sorted(marks, key=lambda e: len(e[0]), reverse=True):     # stable: the prompt-end mark before its durable copy
        if out and out[-1][0] == len(m[0]):
            continue
        tree = dump(m, len(m[0]))
        if tree is None:
            continue
        if out:
            tree = {k: out[0][1][k] if not k.startswith("__") and v is not None and v[0] == "n" else v for k, v in tree.items() if k in out[0][1]}
            if "ctx" in out[0][1].get("__dr__", ()):                   # one context store serves every earlier cut (copied once)
                tree["__dr__"] = out[0][1]["__dr__"]
            if set(tree) | {"__dr__", "__diag__"} != set(out[0][1]) | {"__dr__", "__diag__"}:
                continue
        out.append((len(m[0]), tree))
    return (out, ref[:out[0][0]], False) if out else None


def _mark_of(tree: dict, live: dict, n: int, dev) -> dict:
    """the session snapshot (state_iface.snapshot_prefix) a parked tree stands for, on the session's device; its window rows and recurrent states stay in
    host RAM where a mark taken here would leave them (state_iface.marks_leave), its index rows are the session's own (a view)"""
    from kyojin_core.spec.state_iface import _kind_of, marks_leave
    out = {}
    for k, ent in tree.items():
        if k in ("__dr__", "__diag__"):
            continue
        if ent is None:
            out[k] = None
        elif ent[0] == "n":
            out[k] = ("n", n)
        elif ent[0] == "hook" and hasattr(kind := _kind_of(live[k]), "mark_at") and int(live[k].get("n", 0)) >= n:
            out[k] = (*ent[:-1], kind.mark_at(live[k], n))
        else:
            home = next((a.device for a in _arrays(live[k])), None) if ent[0] in ("ring", "inplace") else None
            if home is not None and marks_leave(home):
                for a in _arrays(ent):
                    a._home = home                                     # as state_iface._to_host tags its copies
            else:
                ent = _to_device(ent, dev) if dev is not None else ent
            spec = {x: live[k][x] for x in ("spec", "max_ctx") if x in live[k]}
            out[k] = tuple(ent[:6]) if ent[0] == "ring" else ("refs", {**spec, **ent[1]}) if ent[0] == "refs" else tuple(ent[:2]) if ent[0] == "inplace" else tuple(ent)
    return out


class HostPark(RestoreCost):
    """the parked conversations, newest last; the lookup half of the disk tier (peek / is_end / load), so the one restore walk serves both"""
    label = "kv-park"

    def __init__(self, log=print, free=_ram_free, unified: bool | None = None):
        self._unified = unified
        bound = (lambda: _ram_free(unified)) if (free is _ram_free and unified is not None) else free
        self._bound_free = bound if free is _ram_free else None
        self.log, self.free, self.stats = log, bound, {"parked": 0, "taken": 0, "errors": 0, "bytes_loaded": 0, "load_s": 0.0}
        self._took = None                                              # the entry `load` moved out, until its restore is done
        self._looked = float("-inf")                                   # when `trim` last read the host's memory
        self.held, self._out = [], None                                # [(tokens, marks, by_row, bytes, KV buffers)]; (marks, tokens, KV buffers) of the entry just taken

    def __len__(self) -> int:
        return len(self.held)

    def bytes(self) -> int:
        return sum(e[3] for e in self.held)

    def _rows(self, e, ids, below: int) -> int:
        """the tokens of the prompt `ids` entry e gives, less than `below`"""
        n = common_prefix(e[0], ids)
        return min(n, below - 1) if e[2] else next((m for m, _ in e[1] if m <= n and m < below), 0)

    def _best(self, ids, above: int = 0, below: int | None = None):
        top = min(len(ids), below or len(ids))                         # (one row at least is left to read)
        return max(((n, i) for i, e in enumerate(self.held) if (n := self._rows(e, ids, top)) > above), default=(0, -1))

    def peek(self, ids, above: int = 0, below: int | None = None) -> int:
        return self._best(ids, above, below)[0]

    def covers(self, ids) -> bool:
        """an entry as long or longer already serves every one of these rows"""
        return any(e[2] and e[0][:len(ids)] == ids for e in self.held)

    def _faster(self, ids, n: int, above: int = 0) -> bool:
        """is restoring the parked ids[:n] faster than reading its rows past `above`, the ones a session holds (RestoreCost)?"""
        i = self._best(ids, n - 1, n + 1)[1]
        return i < 0 or self._pays(self.held[i][3], n - above)

    worth = _faster

    def is_end(self, ids, n: int) -> bool:
        return True

    def load(self, ids, n: int, template=None):
        """the entry stays parked (more clients may share its prefix) and becomes the most recently used"""
        i = self._best(ids, n - 1, n + 1)[1]
        if i < 0:
            return None
        self.stats["taken"] += 1
        self._took = held_ids, marks, by_row, _, bufs = self.held.pop(i)
        self.held.append(self._took)
        self._out = marks, held_ids, bufs
        self._t0 = time.perf_counter()
        return next(t for m, t in marks if by_row or m == n), None

    def put_back(self) -> None:
        """the restore of the entry `load` gave ran out of device memory: the host copy is still held, nothing was taken"""
        self._took = self._out = None

    def discard(self) -> None:
        """the entry `load` gave cannot be restored (not for lack of memory): it goes, the next client would fail the same way"""
        if self._took is not None:
            self.held = [e for e in self.held if e is not self._took]
            self._took = self._out = None

    def restored(self, sess: dict, ids, n: int, dev) -> None:
        """the entry `load` gave is in the session at row n: its earlier marks go before the one the restore made, and its KV buffers go with the
        session, whose next park then copies only the rows it gained"""
        if self._took is not None:
            self.stats["bytes_loaded"] += self._took[3]
            self.stats["load_s"] += time.perf_counter() - self._t0
        (marks, held_ids, bufs), self._out, self._took = self._out or ((), (), {}), None, None
        if bufs:
            sess["park_rows"] = held_ids, bufs
        live = sess["ex"].state
        sess["lead_snaps"] = [(list(ids[:m]), _mark_of(t, live, m, dev)) for m, t in reversed(marks) if m < n] + list(sess.get("lead_snaps") or ())

    def _thin(self, need: int, pin=None) -> int:
        """take the marks past FEWEST off the entries, the oldest first, never `pin`, until `need` bytes are free; the bytes it freed"""
        freed = 0
        for i, e in enumerate(self.held):
            if freed >= need:
                break
            ids, marks, by_row, size, bufs = e
            if e is pin or len(marks) <= FEWEST:
                continue
            parts, was = _parts(marks), size
            while len(marks) > FEWEST and freed + was - size < need:
                marks = _fewer(marks)
                size = _size(marks, parts)
            self.held[i] = ids, marks, by_row, size, bufs
            freed += was - size
        return freed

    def save(self, sess: dict, ids, coming, keep: int, least: int) -> bool:
        """park what `sess` holds (the tokens `ids`), at most `keep` conversations; `coming` = the prompt about to be read: the entry it goes on from
        is not dropped for this one. Its marks: _worth_keeping, and fewer when the room is short"""
        t0 = time.perf_counter()
        why: list = []
        got = held_marks(sess, ids, why)
        cause = f"state cannot be copied: {why[0][1]}" if why else "no prompt-end mark"
        if got is None or len(got[1]) < least:
            if len(ids) >= least:                                      # a conversation is lost here: its next turn reads it all again
                only = "" if got is None else f"; only {len(got[1])} can be copied"
                self.log(f"kv-park: {len(ids)} tokens NOT kept ({cause}{only})")
            return False
        if why and why[0][0] > len(got[1]):
            self.log(f"kv-park: mark at {why[0][0]} not copied ({why[0][1]}); falling back to {len(got[1])} tokens")
        marks, ids, by_row = got
        if self.covers(ids):
            return False
        parts = _parts(marks)
        marks = _worth_keeping(marks, parts, least)
        size = _size(marks, parts)
        held = self.bytes()                                            # (free no longer counts them: without the "+ held" the park grew at every save)
        free = self.free()                                             # never under what it holds while the floor stands: a full park replaces its oldest
        cap = max(held, int((free + held) * RAM_SHARE)) if free >= 0 else max(0, held + free)
        while size > cap and len(marks) > FEWEST:
            marks = _fewer(marks)
            size = _size(marks, parts)
        if size > cap:
            info = _ram_info(self._unified) if self.free is self._bound_free else None
            extra = (f", avail {info[0] / 2**20:.0f} / total {info[1] / 2**20:.0f} / floor {info[2] / 2**20:.0f} MiB"
                     if info is not None else "")
            self.log(f"kv-park: {len(ids)} tokens NOT kept ({size / 2**20:.0f} MiB, over the host budget of {cap / 2**20:.0f} MiB{extra})")
            return False
        earlier = sess.pop("park_rows", None) or next(((e[0], e[4]) for e in reversed(self.held) if e[4] and e[0] == ids[:len(e[0])]), ((), {}))
        self.held = [e for e in self.held if e[0] != ids[:len(e[0])]]          # an earlier turn of this conversation
        pin = self._best(coming)[1]
        pin = self.held[pin] if pin >= 0 else None
        if (over := self.bytes() + size - cap) > 0:                    # the marks past FEWEST go before any conversation does, the oldest's first
            over -= self._thin(over, pin)
            while over > 0 and len(marks) > FEWEST:
                marks, was = _fewer(marks), size
                size = _size(marks, parts)
                over -= was - size
            pin = next((e for e in self.held if pin is not None and e[0] == pin[0]), None)
        while (old := next((e for e in self.held if e is not pin), None)) is not None and (len(self.held) >= keep or self.bytes() + size > cap):
            self._drop(old, cap)
        done, seen, bufs, same = {}, {}, {}, common_prefix(earlier[0], ids)          # a KV row depends on the tokens up to its own: same prefix, same rows
        held_already = 0                                                   # bytes an earlier park of this conversation left in host RAM
        for at, leaf in _rows_leaves(marks[0][1]):
            old = earlier[1].get(at)
            bufs[at], done[id(leaf)], kept = _append_rows(leaf, old, same)
            held_already += kept * leaf[:1].numel() * leaf.element_size()
        self.held.append((ids, [(m, _copy(t, done, seen)) for m, t in marks], by_row, size, bufs))
        self.stats["parked"] += 1
        self.log(f"kv-park: {len(ids)} tokens kept in host RAM ({size / 2**20:.0f} MiB, {(size - held_already) / 2**20:.0f} read, {time.perf_counter() - t0:.2f}s)")
        return True

    def _drop(self, entry, budget: int) -> None:
        self.held.remove(entry)
        self.log(f"kv-park: {len(entry[0])} tokens dropped ({entry[3] / 2**20:.0f} MiB; {len(self.held)} held, host budget {budget / 2**20:.0f} MiB)")

    def trim(self, now: float | None = None) -> int:
        """another process took the host RAM under the floor: the oldest copies go until it stands again. At most one look every TRIM_EVERY_S.
        Returns the copies dropped."""
        now = time.monotonic() if now is None else now
        if not self.held or now - self._looked < TRIM_EVERY_S:
            return 0
        self._looked, free, n = now, self.free(), 0
        if free < 0:
            keep = max(0, self.bytes() + free)
            self._thin(self.bytes() - keep)
            while self.held and self.bytes() > keep:
                self._drop(self.held[0], keep)
                n += 1
        return n

    def clear(self) -> None:
        self.held.clear()
