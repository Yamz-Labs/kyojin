"""The KV of an MTP head layer (spec/heads/mtp_head.PackMTPHead.ensure), written once: when it rewinds and how (KvRewind, every drafter), and how one
head's rows are cloned into another (HeadKv, the store half of a slot drafter). Layouts: {kk, vv, n} static or packed, a {kk, vv} / {k, v} cat store,
the MLA latent {"k", "n"}, each with an optional indexer state: k-pool ({"pk", "gt_buf", "ik_buf", "n"}, graph/kpool_block.buffered) or QSA
({"blk_k", "tail_k", "n"}).

The k-pool state of rows [0, w) holds: pk[p] = the pooled key of every complete group p < w // k, and the ring gt_buf / ik_buf where slot
i holds the last committed row r with r % k == i. Rewinding it to n < w (a prefix hit at cached = n + 1) keeps the groups below n // k and
needs the partial group of n (rows (n // k) * k .. n - 1, slots 0 .. n % k - 1) still in the ring: true when n % k == 0 (no partial group)
or when no committed row lies in a later group (w <= (n // k + 1) * k). Stale entries past n (pk of later groups, ring slots >= n % k) are
invisible (the indexer only sees a group once its last row is before the query position, and that row is rewritten first) and are
overwritten by the new rows. w = the drafter's committed rows (PackMTPDrafter.mv): the host "n" of the state is not kept in graph mode.

A wrong head state only lowers the acceptance (the trunk verifies every draft); the output never depends on it."""
from __future__ import annotations

import contextlib
from typing import Any

from kyojin_core.backends import caps
from kyojin_core.graph.ops import get_ops
from kyojin_core.kv.live import copy_rows
from kyojin_core.spec.heads.mtp_head import INDEXERS, is_static_kv
from kyojin_core.spec.state_iface import _kind_of, note_ring_tops, own, rings_hold

MARKS_KEEP = 64                                                  # prefix marks a drafter keeps (a 4u run evicted the 8K mark: 32K reps lost the hit)


def _is_buf(x) -> bool:
    return x is not None and hasattr(x, "shape") and hasattr(x, "dtype") and callable(getattr(x, "copy_", None))


def _counted_qsa(st) -> bool:
    """a QSA slot with its host row count: block keys and open-block rows at their position, tensors written in place or arrays rebound"""
    return isinstance(st, dict) and st.get("tail_k") is not None and "n" in st


def mla_static(st) -> bool:
    """the head's MLA latent store: one [cap, kv_lora + rope] tensor indexed by position + its host length (no k / v pair, no cat store)"""
    return isinstance(st, dict) and _is_buf(st.get("k")) and "n" in st and "v" not in st and "kk" not in st


def kpool_static(kp) -> bool:
    return isinstance(kp, dict) and all(_is_buf(kp.get(x)) for x in ("pk", "gt_buf", "ik_buf"))


def kpool_holds(kp, written: int, n: int) -> bool:
    """the k-pool state after `written` committed rows can continue from row n (see the module doc); n >= written: the rows written .. n - 1
    are committed first from the head's own state (always consistent)"""
    if not kpool_static(kp):
        return False
    k, n, written = int(kp["gt_buf"].shape[0]), int(n), int(written)
    if n < 0 or k <= 0:
        return False
    if n >= written or n % k == 0:
        return True
    return written <= (n // k + 1) * k


def kv_layout(st) -> tuple:
    """(kind, row tensors, their row axis) of a head KV: "rows" = preallocated and position-indexed (with "n"), "cat" = a store grown by
    concatenation, "empty" = never written; None = unknown"""
    if mla_static(st):
        return "rows", ("k",), 0
    if is_static_kv(st) and "vv" in st:
        return "rows", tuple(k for k in ("kk", "vv", "sk", "sv") if k in st), 1      # sk / sv: per-row group scales of a packed store
    if "kk" in st and "vv" in st:
        return None if "_kvfmt" in st else ("cat", ("kk", "vv"), 1)
    if "k" in st and "v" in st:
        return "cat", tuple(k for k in ("k", "v", "pos") if k in st), 0
    return None if "k" in st or "kk" in st else ("empty", (), 0)


def clone_into(src: dict, dst: dict, n: int, partial: dict | None = None) -> bool:
    """dst (ensured, same layout) <- the first n rows of src in place: the KV rows, the indexer's pooled rows up to n // k and its partial-group
    buffers (`partial` {name: tensor}: these instead of src's live ones). False (dst untouched) when the layouts differ or dst is too small"""
    n = int(n)
    sk, dk = src.get("kv"), dst.get("kv")
    lay = kv_layout(sk)
    if lay is None or lay[0] != "rows" or kv_layout(dk) != lay or sk.get("_kvfmt") != dk.get("_kvfmt"):
        return False
    _, keys, ax = lay
    row = lambda t: (*t.shape[:ax], *t.shape[ax + 1:])  # noqa: E731
    if any(row(sk[k]) != row(dk[k]) or sk[k].dtype != dk[k].dtype or min(int(sk[k].shape[ax]), int(dk[k].shape[ax])) < n for k in keys):
        return False
    pools = []
    for slot, (pool, bufs) in INDEXERS.items():
        if (slot in src) != (slot in dst):                             # one side indexed, the other not: different layouts
            return False
        if slot not in src:
            continue
        sp, dp = src[slot], dst[slot]
        if not all(_is_buf(st.get(x)) for st in (sp, dp) for x in (pool, *bufs)) or sp[pool].shape[1:] != dp[pool].shape[1:]:
            return False
        part = {x: (partial or {}).get(x, sp[x]) for x in bufs}
        if any(part[x].shape != dp[x].shape for x in bufs):
            return False
        full = n // int(sp[bufs[0]].shape[0])
        g = min(full + 1, int(sp[pool].shape[0]), int(dp[pool].shape[0]))
        if g < full:
            return False
        pools.append((sp[pool], dp, pool, part, g))
    for t, dp, pool, part, g in pools:
        copy_rows(dp[pool], t, g, 0)
        for x, v in part.items():
            dp[x].copy_(v)
        dp["n"] = n
    for k in keys:
        copy_rows(dk[k], sk[k], n, ax)
    dk["n"] = n
    return True


@contextlib.contextmanager
def pool_scratch(state: dict, clone: bool):
    """around chain steps: their rows are scratch, the open group's buffers of every pooled index are put back after them. They are kept in the
    slot's own copies (mtp_head.reserve_pool), else in a clone (clone=False: a slot without copies is left as the chain wrote it). Arrays that
    are values have nothing to put back: the KV snapshot holds them"""
    pairs = []
    for st in state.values():
        for pool, bufs in INDEXERS.values():
            if isinstance(st, dict) and pool in st and all(_is_buf(st.get(b)) for b in bufs):
                pairs += [(st.get("_save_" + b), st[b]) for b in bufs]
    pairs = [(live.clone() if saved is None else saved.copy_(live), live) for saved, live in pairs if clone or saved is not None]
    yield
    for saved, live in pairs:
        live.copy_(saved)


class KvRewind:
    """the rewind hooks of a drafter over its head's state slots (_mtp_state), any registered state kind on any backend: a row store goes back
    through its kind, an indexer state by its own rule (k-pool: the ring still holds the partial group; QSA: the partial block was snapshotted), both to a
    pooled-block boundary without one. `mv` is the committed length: the host "n" of a slot is not kept in graph mode."""
    ids: list
    mv: int
    TOKEN_SHIFT: int

    def _slots(self) -> list:
        return [(name, st) for name, st in self._mtp_state().items() if st is not None and not (isinstance(st, dict) and not st)]

    # ---- the QSA partial block ----
    def _snap_head(self, n: int) -> None:
        """QSA state (blk_k pooled blocks + tail_k partial block): remember tail_k at head length n (2 KB). The complete blocks below n // R never
        change, so with tail_k back the head state at n is restored exactly: a prefix hit after the head moved on (decode, a later request) resumes
        instead of 'qsa head state cannot rewind'."""
        for _, qs in self._slots():
            if _counted_qsa(qs) and int(qs["n"]) == int(n):
                sn = self.__dict__.setdefault("_qsnaps", {})
                sn[int(n)] = (list(self.ids[:n + self.TOKEN_SHIFT]), own(qs["tail_k"]))
                while len(sn) > MARKS_KEEP:
                    sn.pop(next(iter(sn)))

    def _qsa_snap_at(self, ids, cached: int):
        mk = self.__dict__.get("_qsnaps", {}).get(int(cached) - self.TOKEN_SHIFT)
        return mk[1] if mk is not None and mk[0] == list(ids[:cached]) else None

    # ---- the hooks ----
    def _kv_why(self, ids, cached: int, n: int):
        """why the slots cannot go back to their first n rows, None = they can (or hold no more than that: the rest is committed from the taps)"""
        if self.mv <= n:
            return None
        for name, st in self._slots():
            if isinstance(st, dict) and "tail_k" in st:
                if self._qsa_snap_at(ids, cached) is None:
                    return "qsa head state cannot rewind"
            elif isinstance(st, dict) and "pk" in st:
                if not kpool_holds(st, self.mv, n):
                    return "head KV not rewindable (k-pool ring)"
            elif not hasattr(_kind_of(st), "rewind"):
                return f"head KV not rewindable (state slot {name!r})"
        return None if rings_hold(self._mtp_state(), self.mv, n) else "head KV not rewindable (the window ring moved on)"

    def _rewind_rows(self, n: int, written: int, tail=None) -> bool:
        """the slots, `written` rows long, back to their first n (rows past n are stale and get overwritten); tail: the QSA partial block at n,
        None = n is a block boundary"""
        if written > n:
            if not rings_hold(self._mtp_state(), written, n):
                return False
            note_ring_tops(self._mtp_state(), written)
            try:
                for _, st in self._slots():
                    if isinstance(st, dict) and ("pk" in st or "tail_k" in st):
                        st["n"] = int(n)                                 # pooled rows below n are valid
                        if "tail_k" in st:
                            rows = st["tail_k"] * 0 if tail is None else tail
                            if _is_buf(st["tail_k"]):                    # a captured graph holds the buffer's address
                                st["tail_k"].copy_(rows)
                            else:
                                st["tail_k"] = rows
                    elif not _kind_of(st).rewind(st, {"n": 0}, n):
                        return False
            except Exception:                                            # noqa: BLE001  (a kind with another snapshot layout)
                return False
        self._set_committed(n)
        return True

    def _rewind_to(self, ids, cached: int, n: int, mv_was: int) -> bool:
        return self._rewind_rows(n, mv_was, self._qsa_snap_at(ids, cached))

    def _block_ok(self, r: int) -> bool:
        """the pooled slots are buffers written at their position (a rebuilt pool has no boundary to go back to)"""
        return all(_counted_qsa(st) if "blk_k" in st else _is_buf(st["pk"]) for _, st in self._slots()
                   if isinstance(st, dict) and ("pk" in st or "blk_k" in st))

    def _rewind_block(self, r: int) -> bool:
        return self._rewind_rows(r, self.mv)


class HeadKv(KvRewind):
    """the store half of a slot drafter (paired_mtp.SlotMtp) whose head `m` owns its position-indexed KV (m.state / m.ensure / m.reset / m.set_n):
    the clone hook of every layout, and the head KV's byte count."""
    m: Any
    dev: Any

    KV_APPENDS = False

    # ---- the runner's store hooks ----
    def _on(self) -> tuple:
        return self.m, self.m

    def reset(self, ids):
        self.m.reset()
        self.state.n_ctx = 0                                                                 # a new sequence: no stale prefill position (hstart of the first feed)
        self._reset_pairs(ids)

    def _continue_at(self, ids: list, cached: int, h_last):
        super()._continue_at(ids, cached, h_last)
        self._ext = None

    def _body_begin(self, n: int) -> None:
        self.m.set_n(n)

    def _reserve(self, need: int) -> None:
        self._ensure_pos(need)
        self.m.ensure(need, self.dev)

    def _reset_head(self) -> None:
        self.m.reset()

    def _scratch(self):
        return pool_scratch(self.m.state, clone=False)

    def _snapshot(self):
        return dict(self.m.state["kv"])

    def _drop_chain(self, snap, keep: int = 0) -> bool:
        self.m.state["kv"].clear()
        self.m.state["kv"].update(snap)
        return True

    def _batch_refusal(self):
        """why this head's KV cannot take the batched graph, else None"""
        return head_store_refusal(self.m, self.dev)

    def _kv_packed(self) -> bool:
        """the head KV is the trunk's packed store: it appends contiguous rows"""
        from kyojin_core.kv import qc_static as QC
        return any(QC.is_packed(st) for st in self.m.state.values())

    # ---- bytes ----
    def reserve(self, need):
        self.m.ensure(need, self.dev)

    reserve_rows = reserve

    def kv_bytes_per_token(self) -> int:
        f = getattr(self.m, "kv_bytes_per_token", None)
        return int(f()) if f is not None else 0

    head_kv_bytes = kv_bytes_per_token

    def kv_rows(self) -> int:
        f = getattr(self.m, "kv_rows", None)
        return int(f()) if f is not None else 0

    def _room(self, ids, at: int) -> int:
        """rows the head is sized for to hold a sequence that continues at `at`"""
        return max(at, len(ids)) + self.depth + 2

    # ---- the rewind hooks of the policy ----
    def _mtp_state(self) -> dict:
        return self.m.state if "m" in self.__dict__ else {}

    def _set_committed(self, n: int) -> None:
        self.m.set_n(n)

    # ---- clone into another slot ----
    def _match_store(self, s: dict, need: int) -> None:
        """a preallocated {kk, vv, n} store like `s` with room for `need` rows, where ensure() left none (or another format)"""
        d = self.m.state["kv"]
        if "_kvfmt" in s:                                                 # packed store (kv/qc_static, a packed head KV): same format
            from kyojin_core.kv import qc_static as QC
            if not QC.is_packed(d) or d["_kvfmt"] != s["_kvfmt"] or d["kk"].shape[1] < need:
                for k in ("kk", "vv", "sk", "sv", "_kvx", "_kvpage", "_kvfmt", "n"):
                    d.pop(k, None)
                QC.alloc(d, max(need, int(s["kk"].shape[1])), self.m.nkv, self.m.hd, *s["_kvfmt"], s["kk"].device)
        elif "kk" not in d or d["kk"].shape[1] < need:
            cap = max(2048, -(-int(need) // 1024) * 1024)
            for k in ("kk", "vv"):
                d[k] = s[k].new_zeros((s[k].shape[0], cap, s[k].shape[2]))
        d.setdefault("n", 0)

    def _copy_head(self, src, ids: list, cached: int, n: int, block: bool = False) -> bool:
        ss = src.m.state
        s, partial = ss["kv"], None
        lay = kv_layout(s)
        if lay is None or any(int(s[k].shape[lay[2]]) < n for k in lay[1]) or (lay[0] == "empty" and n != 0):
            return False
        if n == 0:                                                        # source has not committed head rows yet: recommit will fill from taps
            self.m.reset()
            if lay[0] == "rows":
                need = self._room(ids, cached)
                self.m.ensure(need, self.dev)
                if "kk" in s:
                    if not block:
                        self._match_store(s, need)
                    elif "kk" not in self.m.state["kv"] or int(self.m.state["kv"]["kk"].shape[1]) < need:
                        return False
            elif lay[0] == "empty":
                self.m.ensure(self._room(ids, cached), self.dev)
            return True
        if "kpool" in ss and not kpool_holds(ss["kpool"], getattr(src, "mv", 0), n):
            return False
        if "qsa" in ss:
            qs = ss["qsa"]
            if not _is_buf(qs.get("tail_k")):
                return False
            if block:                                                     # no partial block at a boundary: it is recomputed from the kept taps
                partial = {"tail_k": qs["tail_k"].new_zeros(qs["tail_k"].shape)}
            elif int(getattr(src, "mv", -1)) != n or int(qs.get("n", -1)) != n:       # src moved on: its partial block at this length
                partial = {"tail_k": src._qsa_snap_at(ids, cached) if n == cached - 1 else None}
                if partial["tail_k"] is None:
                    return False
        if lay[0] != "rows":                                              # a cat store: private copies of its first n rows, no "n"
            if "qsa" in ss or "kpool" in ss:
                return False
            self.m.reset()
            if n > 0:
                self.m.state["kv"].update({k: s[k].narrow(lay[2], 0, n).clone() for k in lay[1]})
            return True
        need = self._room(ids, cached)
        self.m.ensure(need, self.dev)
        if "kk" in s:
            if not block:
                self._match_store(s, need)
            elif "kk" not in self.m.state["kv"] or int(self.m.state["kv"]["kk"].shape[1]) < need:
                return False
        return clone_into(ss, self.m.state, n, partial)


REFUSE_CAT = ("the batched MTP draft (graph mode) needs a preallocated head KV: a backend whose attn_gqa keeps a static KV store for this layout (static_kv_ok) "
              "(a cat store would keep the pad and chain rows of every round, and its growth cannot be captured)")


def head_store_refusal(head, dev):
    """REFUSE_CAT when the head's KV, after its own ensure() on dev, is not a preallocated position-indexed store, else None. Preallocated:
    {kk, vv, n} (static / packed keys) or {k, n} (MLA latent). A {kk, vv} cat store, or an empty store that the backend
    will grow (a backend without static_kv_ok for the head's layout), is refused. The store kind is probed, never read from an env var."""
    ens = getattr(head, "ensure", None)
    if ens is not None and caps.on_accel(dev):
        ens(1, dev)
    st = getattr(head, "state", {}).get("kv")
    if isinstance(st, dict) and ("kk" in st or "k" in st) and "n" in st:
        return None
    return REFUSE_CAT
