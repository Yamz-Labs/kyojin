# SPDX-License-Identifier: MIT
"""The ids of a prompt with the places where it may be cut: where the tokens of a text prefix end is then read, not encoded again from the start.

Why a cut at an anchor cannot change an id. `tokenizers` first takes the added tokens out of the raw text (leftmost, longest), then normalizes, splits
and merges each text between them alone. An anchor is an added token that is found wherever its text stands:
  * matched on the raw text (normalized=False), with no rule that looks around it (lstrip, rstrip, single_word);
  * no other raw added token contains it, ends with one of its beginnings, and it does not overlap itself: nothing can take its first character.
A piece STARTS with its anchor, so the text after it never sits at offset 0 (Metaspace "first" adds its space only there) and an lstrip token
that follows stops at the same place. What a tokenizer does outside these rules (dropout, truncation, padding, a custom part) gives no anchor: None.
So the ids of a piece depend on its text alone, and are kept from one turn to the next (Kept): a turn encodes its new pieces only.
Pure Python: the tokenizer comes in as an object (tokenizers.Tokenizer), no library is imported here."""
from __future__ import annotations

import json
import re
import sys
import threading
from array import array
from bisect import bisect_left, bisect_right
from collections import OrderedDict

PRE_TOKENIZERS = {"ByteLevel", "Split", "Metaspace", "Whitespace", "WhitespaceSplit", "Digits", "Punctuation", "BertPreTokenizer", "CharDelimiterSplit",
                  "UnicodeScripts"}                                    # each works on one text between two added tokens at a time

PIECE = 512                       # characters: a piece ends at the first anchor this far from its start (a kept piece costs about 250 bytes besides its text)
KEEP_BYTES = 64 << 20             # text + ids of the kept pieces of a server, about 8 bytes per token of English or code: 8M tokens
LONG = 1 << 16                    # characters: longer texts are encoded one at a time, so many long chats that arrive together leave the cores to the engine


def free_encode(tj, text: str) -> list:
    """the ids of one text, other threads running meanwhile: Tokenizer.encode keeps the GIL for the whole text, the batch call gives it back"""
    return tj.encode_batch_fast([text], add_special_tokens=False)[0].ids       # _fast: the character offsets, unused here, are not computed


def _types(part) -> set:
    """the types inside a pre-tokenizer; raises on a custom one"""
    if part is None:
        return set()

    def walk(d):
        return set().union(*(walk(x) for x in d["pretokenizers"])) if d["type"] == "Sequence" else {d["type"]}
    return walk(json.loads(part.__getstate__()))


def _trie_regex(words: list) -> str:
    """one regex for many words: a branch per character, so a "<" of the text costs one step and not one try per word"""
    root: dict = {}
    for w in words:
        node = root
        for c in w:
            node = node.setdefault(c, {})
        node[""] = {}

    def out(node):
        tail = ""
        while len(node) == 1 and "" not in node:                       # a run of single branches, without recursion
            c, node = next(iter(node.items()))
            tail += re.escape(c)
        alts = [re.escape(c) + out(n) for c, n in node.items() if c]
        if not alts:
            return tail
        return tail + "(?:" + "|".join(alts) + ")" + ("?" if "" in node else "")
    return out(root)


def anchors_of(tj) -> dict:
    """{text: id} of the tokenizer's anchors (module docstring), {} when it has none or a rule here is not known to be safe"""
    try:
        if tj.truncation is not None or tj.padding is not None or tj.encode_special_tokens or getattr(tj.model, "dropout", None) is not None:
            return {}
        if tj.normalizer is not None:
            tj.normalizer.__getstate__()                               # a custom (Python) one cannot be written out: raises
        if not _types(tj.pre_tokenizer) <= PRE_TOKENIZERS:
            return {}
        added = tj.get_added_tokens_decoder()
        unk = getattr(tj.model, "unk_token", None)                     # its id also stands for unknown text: useless as a mark
    except Exception:                                                  # noqa: BLE001  (a tokenizer of another shape: no anchor)
        return {}
    raw = [t.content for t in added.values() if not t.normalized and t.content]
    whole = "\0".join(raw)
    ends = {t[-k:] for t in raw for k in range(1, len(t))}             # every proper ending of a raw token
    out = {}
    for i, t in added.items():
        c = t.content
        if not c or c == unk or not t.special or t.normalized or t.lstrip or t.rstrip or t.single_word or c[0].isalnum() or c[0] == "_" or c[0].isspace():
            continue
        if whole.count(c) != 1 or any(c[:k] in ends for k in range(1, len(c) + 1)):
            continue
        out[c] = i
    return {c: i for c, i in out.items() if tj.encode(c, add_special_tokens=False).ids == [i]}


class Kept:
    """text -> its ids, the least recently used dropped over `limit` bytes. Any thread."""

    def __init__(self, limit: int):
        self.limit, self.bytes, self.map, self.lock = limit, 0, OrderedDict(), threading.Lock()

    @staticmethod
    def cost(key, ids) -> int:
        text = key[0] if type(key) is tuple else key
        return sys.getsizeof(text) + sys.getsizeof(ids) + 200          # 200: the entry of the map, the key's tuple

    def get(self, key):
        with self.lock:
            ids = self.map.get(key)
            if ids is not None:
                self.map.move_to_end(key)
            return ids

    def put(self, key, ids: list):
        kept = array("I", ids)
        n = self.cost(key, kept)
        with self.lock:
            if n > self.limit or key in self.map:
                return
            self.map[key] = kept
            self.bytes += n
            while self.bytes > self.limit:
                self.bytes -= self.cost(*self.map.popitem(last=False))


class PromptIds:
    """text -> ids, and where its marks are. marks: characters where a cut is safe; tok_of(k): the token index of mark k; ends: where
    each anchor ends."""

    def __init__(self, text: str, ids: list, marks: list, tok_of, encode, ends: list | None = None, spans: tuple | None = None):
        self.text, self.ids, self.marks, self.tok_of, self.encode, self.ends, self.spans = text, ids, marks, tok_of, encode, ends, spans

    def _prefix(self, t: str):
        """(token index of t's last mark, ids of t after it), None when the marks of `t` are not proven to be those of the prompt"""
        if not self.text.startswith(t):
            return None
        if self.spans is not None:                                     # a prompt that marks its own control tokens: the same ones, in the same places
            sp = getattr(t, "special_spans", None)
            if sp is None or tuple(sp) != self.spans[:len(sp)]:
                return None
            k = len(sp) - 1
        else:
            k = bisect_left(self.marks, len(t)) - 1
            if k >= 0 and self.ends[k] > len(t):                       # t stops inside this anchor: it is plain text there
                k -= 1
        at, tok = (self.marks[k], self.tok_of(k)) if k >= 0 else (0, 0)
        return tok, self.encode(str(t)[at:]) if len(t) > at else []

    def locate(self, t: str) -> int | None:
        """how many tokens `t` has when they are the first ones of the prompt; 0: they are not; None: not proven, encode it"""
        p = self._prefix(t)
        if p is None:
            return None
        tok, tail = p
        return tok + len(tail) if self.ids[tok:tok + len(tail)] == tail else 0

    def prefix(self, t: str) -> list | None:
        """the ids of `t`, None: not proven, encode it"""
        p = self._prefix(t)
        return None if p is None else self.ids[:p[0]] + p[1]


class PromptEncoder:
    """The prompts of one tokenizer (tokenizers.Tokenizer), any thread. __call__ gives a PromptIds, or None: encode as usual."""

    def __init__(self, tj, keep: int = KEEP_BYTES):
        self.tj = tj
        self.anchors = anchors_of(tj)
        self.ids = frozenset(self.anchors.values())
        self.find = re.compile(_trie_regex(list(self.anchors))) if self.anchors else None
        self.kept = Kept(keep)
        self.long = threading.Lock()

    def encode(self, tj, text: str) -> list:
        if len(text) < LONG:
            return free_encode(tj, text)
        with self.long:
            return free_encode(tj, text)

    def _segment(self, plain, text: str):
        """the ids of the text between two control tokens; the key is a tuple: the same text has other ids when its special tokens count"""
        ids = self.kept.get((text,))
        if ids is None:
            ids = self.encode(plain, text)
            self.kept.put((text,), ids)
        return ids

    def __call__(self, text: str) -> PromptIds | None:
        from .ds41_render import _Prompt, tokenize_prompt
        if isinstance(text, _Prompt):
            toks: list = []
            ids = tokenize_prompt(text, self.tj, toks=toks, segment=self._segment)
            plain = tokenize_plain(self.tj)
            return PromptIds(text, ids, [e for _, e in text.special_spans], toks.__getitem__, lambda s: self.encode(plain, s), spans=tuple(text.special_spans))
        if self.find is None:
            return None
        return self._pieces(text)

    def _pieces(self, text: str) -> PromptIds | None:
        found = [m.span() for m in self.find.finditer(text)]
        starts, first = [0], [0]                                       # each piece: its first character, its first mark
        for k, (s, _) in enumerate(found):
            if s - starts[-1] >= PIECE:
                starts.append(s)
                first.append(k)
        n = len(starts)
        starts.append(len(text))
        first.append(len(found))
        keys = [text[starts[i]:starts[i + 1]] for i in range(n)]
        have = [self.kept.get(k) for k in keys]
        ids: list = []
        at = []                                                        # the token index where each piece starts
        i = 0
        while i < n:
            if have[i] is not None:
                at.append(len(ids))
                ids.extend(have[i])
                i += 1
                continue
            j = i + 1
            while j < n and have[j] is None:
                j += 1
            new = self.encode(self.tj, text[starts[i]:starts[j]])      # neighbours that are not kept: one encode
            marks = [t for t, x in enumerate(new) if x in self.ids]
            if len(marks) != first[j] - first[i]:                      # an anchor's id also came from plain text: which is which is not known
                return None
            cut = [0] + [marks[first[p] - first[i]] for p in range(i + 1, j)] + [len(new)]
            for p in range(i, j):
                self.kept.put(keys[p], new[cut[p - i]:cut[p - i + 1]])
                at.append(len(ids) + cut[p - i])
            ids.extend(new)
            i = j

        def tok_of(k):
            p = bisect_right(first, k, 0, n) - 1                       # the piece of mark k, then the k-th anchor id inside it
            left = k - first[p]
            for t in range(at[p], len(ids)):
                if ids[t] in self.ids:
                    if left == 0:
                        return t
                    left -= 1
            raise IndexError(k)
        return PromptIds(text, ids, [s for s, _ in found], tok_of, lambda s: self.encode(self.tj, s), ends=[e for _, e in found])


def tokenize_plain(tj):
    """the tokenizer without its added tokens that tokenize_prompt uses between two control tokens"""
    from .ds41_render import _literal_tokenizer
    return _literal_tokenizer(tj, tj.get_vocab_size(with_added_tokens=False), len(tj.get_added_tokens_decoder()))[0]
