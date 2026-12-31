# SPDX-License-Identifier: MIT
"""Stream text: incremental detokenization (a multi-byte character cut by a token boundary waits for its tail) and Reply (token ids in, parser events out,
stop strings cut the text before the parser sees it). `app` is anything with decode(ids) -> str. No mlx, no torch."""
from __future__ import annotations


class Detok:
    """Incremental detokenization on the ids so far (a multi-byte character cut by a token boundary waits for its tail)."""

    def __init__(self, app):
        self.app, self.ids, self.prefix, self.read = app, [], 0, 0

    def push(self, tok: int) -> str:
        self.ids.append(tok)
        old = self.app.decode(self.ids[self.prefix:self.read])
        new = self.app.decode(self.ids[self.prefix:])
        if len(new) > len(old) and not new.endswith("�"):
            self.prefix, self.read = self.read, len(self.ids)
            return new[len(old):]
        return ""

    def flush(self) -> str:
        old = self.app.decode(self.ids[self.prefix:self.read])
        new = self.app.decode(self.ids[self.prefix:])
        self.prefix = self.read = len(self.ids)
        return new[len(old):]

    def push_many(self, toks) -> str:
        """The text of several tokens with two decodes instead of two per token. Taken only when the window grows cleanly; a window that ends
        inside a character, or whose new text does not extend the old, goes token by token from the state before the batch (the same text
        `push` gives, piece by piece). While `VERIFY_LEFT` > 0 the first batches are also run token by token on a copy: a tokenizer whose
        decode depends on the window start (clean-up of spaces, say) is found out and batching is switched off for the process."""
        global VERIFY_LEFT, BATCH_BAD
        n = len(toks)
        if n == 0:
            return ""
        if n == 1 or BATCH_BAD:
            return "".join([self.push(t) for t in toks])
        state = (len(self.ids), self.prefix, self.read)
        shadow = None
        if VERIFY_LEFT > 0:
            VERIFY_LEFT -= 1
            shadow = Detok(self.app)
            shadow.ids, shadow.prefix, shadow.read = list(self.ids), self.prefix, self.read
        self.ids.extend(toks)
        old = self.app.decode(self.ids[self.prefix:self.read])
        new = self.app.decode(self.ids[self.prefix:])
        if new.startswith(old) and len(new) > len(old) and not new.endswith("�"):
            self.prefix, self.read = self.read, len(self.ids)
            out = new[len(old):]
        else:
            del self.ids[state[0]:]
            out = "".join([self.push(t) for t in toks])
            return out
        if shadow is not None:
            ref = "".join([shadow.push(t) for t in toks])
            if ref != out:                                       # not the per-token text: serve per token from here on, and give this batch's reference
                BATCH_BAD = True
                self.ids, self.prefix, self.read = shadow.ids, shadow.prefix, shadow.read
                return ref
        return out


VERIFY_LEFT = 64                    # batches checked against the per-token text before the batched path is trusted
BATCH_BAD = False


class HiddenThink:
    """The reply limit of a request whose think block is hidden (parser.hide_reasoning): the block and its two tags are not counted, every other token is.
    Read on the raw decoded text, so text held back for a stop string does not move the boundary. A reply that never opens a block is counted from its
    first token. `inside`: the prompt already ends inside the block."""

    def __init__(self, tags: tuple, inside: bool, limit: int):
        self.tags, self.inside, self.limit = tags, inside, limit
        self.n, self.tail = 0, ""

    def full(self, text: str) -> bool:
        """`text` = what one more token decoded to. True: that token was the last one the limit allows."""
        was, s = self.inside, self.tail + text
        while (at := s.find(tag := self.tags[self.inside])) >= 0:
            s, self.inside = s[at + len(tag):], not self.inside
        self.tail = s[max(0, len(s) - len(self.tags[self.inside]) + 1):]
        if was or self.inside:
            return False
        self.n += 1
        return self.n >= self.limit


class Reply:
    """Token ids in, parser events out. Stop strings cut the text before the parser sees it."""

    def __init__(self, app, parser, stops: list, hidden: HiddenThink | None = None):
        self.hidden, self.capped = hidden, False                 # capped: the reply ended on the hidden-thinking limit
        self.detok, self.parser = Detok(app), parser
        self.stops = [s for s in stops if s]
        self.hold = max((len(s) for s in self.stops), default=1) - 1
        self.buf = ""
        self.stopped = False
        self.stop_word = None                                    # the stop string that ended the reply (llama.cpp /completion stopping_word)
        self.n_tokens = 0

    def _release(self, final: bool) -> list:
        if self.stops:
            cut = [(self.buf.find(s), s) for s in self.stops if self.buf.find(s) >= 0]
            if cut:
                pos, self.stop_word = min(cut)
                text, self.buf, self.stopped = self.buf[:pos], "", True
                return self.parser.feed(text) if text else []
            keep = 0 if final else self.hold
        else:
            keep = 0
        cut = max(0, len(self.buf) - keep)                       # (a negative slice index released the held tail of a buffer shorter than `hold`: a stop string cut by the release was never found)
        text, self.buf = self.buf[:cut], self.buf[cut:]
        return self.parser.feed(text) if text else []

    def push(self, tok: int) -> list:
        if self.stopped:
            return []
        self.n_tokens += 1
        text = self.detok.push(tok)
        self.buf += text
        ev = self._release(False)
        if self.hidden is not None and not self.stopped and self.hidden.full(text):
            self.buf += self.detok.flush()
            ev += self._release(True)
            if not self.stopped:                                 # else a stop string was in the held text: that ends the reply
                self.stopped = self.capped = True
        return ev

    def push_many(self, toks) -> list:
        """The parser events of several tokens at once. With stop strings the tokens go one by one (`n_tokens` counts up to the token that
        completed the stop string, and the usage line reports it)."""
        if self.stopped:
            return []
        if self.stops or self.hidden is not None or len(toks) == 1:
            ev = []
            for t in toks:
                ev += self.push(t)
            return ev
        self.n_tokens += len(toks)
        self.buf += self.detok.push_many(toks)
        return self._release(False)

    def drain(self) -> list:
        """the events of the text still held back (a stop string, a cut character): no more tokens of this request are coming"""
        if self.stopped:
            return []
        self.buf += self.detok.flush()
        return self._release(True)

    def finish(self) -> list:
        return self.drain() + self.parser.finish()

