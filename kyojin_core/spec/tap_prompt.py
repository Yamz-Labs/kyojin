"""Prompt state of an MLX tap drafter (an MTP layer fed the trunk's prompt taps): what MlxEngine keeps beside the trunk snapshot of the same prompt
prefix in its prefix cache, so a request that restores that prefix (or continues the live state) resumes the drafter there and feeds it only the
taps after it, instead of re-reading every prompt pair into the MTP layer before its first token (Hy4 nextn: +3.8 s of TTFT on a 31.8K cached prefix).

A drafter using it holds `ex` (its layer Executor), `head.new_executor()`, `ids`, `pend` (tap rows not yet paired, oldest first) and `mv`. Its prompt
state at q tokens = every pair whose token index is < q committed to the layer, the tap row h_{q-1} pending: a function of the first q prompt tokens
(and their taps) only, so it is valid for any prompt that starts with them. TOKEN_SHIFT = q - mv at such a point (pairs (h_{j-1}, tok_j): 0;
pairs (h_j, tok_{j+1}): 1)."""
from __future__ import annotations

from typing import Any

from kyojin_core.engine.prefix_cache import prefix_digests


class TapPromptState:
    TOKEN_SHIFT = 0
    ex: Any
    head: Any
    ids: list
    pend: list
    mv: int
    rope_delta = 0

    def set_prompt_rope(self, delta: int) -> None:
        """the rope delta of this prompt's rows after its images (0 = text), on the layer's executor and on the ones made for it later"""
        self.rope_delta = self.ex.rope_delta = int(delta)

    def _settle_open(self) -> None:
        """hook: drop draft rows an open chain left in the layer (only committed pairs may be kept)"""

    def prompt_state(self):
        """{q, mv, h, st} at the drafter's current committed point, or None (nothing committed / no pending tap row)"""
        from kyojin_core.engine.stepper_ops import snapshot_state_map
        self._settle_open()
        if not self.pend or self.mv <= 0:
            return None
        rows = self.pend[0]
        if int(rows.shape[0]) <= 0:
            return None
        q = int(self.mv) + int(self.TOKEN_SHIFT)
        if q > len(self.ids):
            return None
        return {"q": q, "mv": int(self.mv), "h": rows[:1], "st": snapshot_state_map(self.ex.state)}

    def prompt_restore(self, snap) -> int:
        """resume at a prompt_state of the current prompt's first q tokens (the caller checked them): a fresh layer state holding exactly what
        it held there, h_{q-1} pending; returns q (the taps of positions >= q are still to feed)"""
        from kyojin_core.engine.stepper_ops import restore_state_map
        self.ex = self.head.new_executor()
        self.ex.rope_delta = self.rope_delta
        restore_state_map(self.ex.state, snap["st"])
        self._continue_at(self.ids, int(snap["q"]), snap["h"])
        return int(snap["q"])


class TapPromptMixin:
    """Prompt ingestion of a tap drafter for an engine with a prefix cache: the drafter's prompt state is kept with the prefix entries and
    resumed from the deepest one. Needs of the engine: pc_on, prefix (.entries, .stale, .ns, .store), _pc_draft, _tap_tail_chunks()."""

    def _draft_ingest(self, dr, ids, tail=None, pc=None, text=None, delta: int = 0) -> None:
        """prompt ingestion of a tap drafter (before the first token): the prompt's taps from the deepest state it can resume, its own live one
        (the previous request's, taken back to the shared prefix) or the one kept with the prefix-cache entry this prompt restored, else all of the
        tap tail into a reset drafter; every prefix-cache entry of this prompt read without a drafter state gets the one at its length (billed with it).
        tail / pc: a batch lane's own tap tail and the drafter state kept with the entry it restored (the wave's arm; a solo lane uses the engine's)
        text: what the drafter reads where `ids` are only keys (an image prompt: the image token in the text, the image's digest in the keys);
        delta: the rope delta of the rows after the images"""
        old, keys, text = getattr(dr, "prompt_keys", None), text is not None, ids if text is None else text
        if (rope := getattr(dr, "set_prompt_rope", None)) is not None:
            rope(delta)
        base, chunks, tot = tail if tail is not None else self._tap_tail_chunks()
        q0 = 0
        solo = tail is None
        c = self._pc_draft if solo else pc
        q = int(c["q"]) if c is not None else 0
        if not (base <= q <= base + tot and q <= len(ids)) or q and c.get("key") != prefix_digests(ids, [q])[0]:
            q = 0
        live = dr.continues(text) if self.pc_on else 0
        hb0 = int(getattr(dr, "hb", 0) or 0)
        if live and (old or keys):                                # two images read as the same tokens: only the keys tell them apart
            had = [*old, *dr.ids[max(0, len(old) - hb0):]] if old else ([None] * hb0 + dr.ids)
            live = next((i for i in range(live) if had[i] != ids[i]), live)
        dr.prompt_keys = list(ids) if keys else None
        if live > q and base <= live <= base + tot and dr.reuse_prefix(text, live):
            q0 = live
        else:
            if q:
                dr.reset(text)
                q0 = dr.prompt_restore(c)
            elif base > 0 and getattr(dr, "cold_resume", None) is not None:
                dr.cold_resume(text, base)
            else:
                dr.reset(text)
        if solo:
            self._pc_draft = None
        hb = int(getattr(dr, "hb", 0) or 0)
        p = base
        for ch in chunks:
            end = p + int(ch.shape[0])
            if end > q0:
                dr.feed(ch[q0 - p:] if p < q0 else ch, max(p, q0) - hb)
                self._draft_keep(dr, ids, end)
            p = end

    def _draft_keep(self, dr, ids, n: int) -> None:
        """the prefix-cache entry of ids[:n] (this prompt's snapshot at n), when it has no drafter state yet, gets the drafter's prompt state at n"""
        if not self.pc_on or n <= 0:
            return
        key = prefix_digests(ids, [n])[0]
        ent = self.prefix.entries.get(key)
        if ent is None or ent[2] is not None or key in self.prefix.stale or ent[0][3] != self.prefix.ns:
            return
        d = dr.prompt_state()
        if d is None or d["q"] != n:
            return
        d["key"] = key
        self.prefix.store(key, ent[0], draft=d, ns=ent[0][3], replace=True, spare=(key,))
