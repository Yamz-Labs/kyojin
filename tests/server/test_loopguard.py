"""Unit tests for server/loopguard.py (ThinkGuard, ContentGuard, ReplyGuard)."""
from __future__ import annotations

import random

import pytest

from kyojin_core.chat.events import ParserBase
from kyojin_core.server.loopguard import SUSTAIN, WINDOW, ContentGuard, ReplyGuard, ThinkGuard


class _PlainParser(ParserBase):
    pass


class _ThinkParser(ParserBase):
    def __init__(self, mode: str = "reasoning"):
        self.mode = mode

    @property
    def think_mode(self):
        return self.mode


def test_content_guard_catches_runaway_period():
    cg = ContentGuard()
    pattern = [10, 20, 30, 40, 50, 60, 70, 80]
    hit = None
    for _ in range(25):
        hit = cg.feed(pattern)
        if hit is not None:
            break
    assert hit is not None
    assert hit["kind"] == "content_period"
    assert hit["period"] == len(pattern)
    assert hit["tokens"] <= 140


def test_content_guard_allows_normal_repetitive_code():
    cg = ContentGuard()
    # 4 repetitions of a 10-token line (normal code/table) must NOT trigger
    pattern = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    for _ in range(4):
        assert cg.feed(pattern) is None
    # Non-repeating stream must NOT trigger
    assert cg.feed(list(range(500))) is None


def test_content_guard_catches_long_period_text_loop():
    cg = ContentGuard()
    block = (
        "- **target_probs / target_probs_np** — both implement the same sampling transform "
        "(temperature, top_k, top_p, min_p) on [M, V] logits, returning float32 probabilities.\n"
        "- **verify_batch / verify_np** — both implement the exact rejection-sampling round.\n"
    )
    hit = None
    for i in range(20):
        # Distinct token ids per repetition (period > 64) so only the text rule catches it
        toks = list(range(i * 100, i * 100 + 20))
        hit = cg.feed(toks, block)
        if hit is not None:
            break
    assert hit is not None
    assert hit["kind"] == "content_text"


def test_reply_guard_watches_content_even_without_think_parser():
    rg = ReplyGuard(_PlainParser())
    assert rg.on is True
    assert rg.think_on is False
    pattern = [1, 2, 3, 4]
    res = None
    for _ in range(2 * SUSTAIN // len(pattern)):
        res = rg.observe(pattern, [], was_think=False)
        if res is not None:
            break
    assert res == "content_loop" and len(rg.gen) >= SUSTAIN


def test_reply_guard_distinguishes_think_and_content_loops():
    p = _ThinkParser("content")
    rg = ReplyGuard(p)
    assert rg.on is True
    assert rg.think_on is True
    pattern = [7, 8, 9, 10, 11]
    res = None
    for _ in range(2 * SUSTAIN // len(pattern)):
        res = rg.observe(pattern, [], was_think=False)
        if res is not None:
            break
    assert res == "content_loop" and len(rg.gen) >= SUSTAIN


def _answer(pieces):
    """(token id, text) pairs fed one by one as answer text -> (result, tokens fed)"""
    rg = ReplyGuard(_PlainParser())
    for t, text in pieces:
        if res := rg.observe([t], [("content", text)], was_think=False):
            return res, len(rg.gen)
    return None, len(rg.gen)


@pytest.mark.parametrize("side", [8, 16, 32])
def test_a_zero_grid_in_the_answer_is_not_cut(side):
    cell = [(1, "0"), (2, ","), (3, " ")]                    # 3 tokens a cell, no row break: the most periodic form of the grid
    assert _answer(cell * side * side) == (None, 3 * side * side)


def test_an_empty_table_in_the_answer_is_not_cut():
    row = [(1, "|"), (2, "      "), (1, "|"), (2, "      "), (1, "|"), (2, "      "), (3, "|\n")]
    assert _answer(row * 20) == (None, 140)


def test_an_endless_line_in_the_answer_is_cut():
    line = [(10 + i, w) for i, w in enumerate("Let me check the sum of the two terms once more .\n".split(" "))]
    res, n = _answer(line * (3 * SUSTAIN // len(line)))
    assert res == "content_loop" and SUSTAIN <= n <= 2 * SUSTAIN


# ------------------------------------------------------------------------------------------------ the thinking block


def _words(rnd, chars):
    """text that never repeats itself"""
    out, n = [], 0
    while n < chars:
        w = "".join(rnd.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rnd.randint(2, 9)))
        out.append(w)
        n += len(w) + 1
    return " ".join(out)[:chars]


def _think(text, step=4):
    """the text fed as a stream of small tokens -> the first hit, or None"""
    g = ThinkGuard()
    for i in range(0, len(text), step):
        if hit := g.feed([i], text[i:i + step]):
            return hit
    return None


@pytest.mark.parametrize("again", [
    "## Checking the boundary conditions of the recurrence\n",
    "$$ S_n = \\sum_{k=1}^{n} \\frac{1}{k(k+1)} = 1 - \\frac{1}{n+1} $$\n",
    "| step | value of the left side | value of the right side | equal |\n",
], ids=["heading", "equation", "table_row"])
@pytest.mark.parametrize("between", [80, 1500, 6000])
def test_a_line_that_comes_back_between_other_text_is_not_a_loop(again, between):
    rnd = random.Random(between)
    assert _think("".join(again + _words(rnd, between) + "\n" for _ in range(10))) is None


LOOPS = {
    "word": ("wait ", "exact", 4400),
    "line": ("Let me check the sum of the two terms once more.\n", "exact", 4400),
    "sentence": ("So the answer must be the one I had, but let me verify that again. ", "exact", 4400),
    "paragraph_900": (_words(random.Random(1), 899) + "\n", "exact", 5200),
    "block_3000": (_words(random.Random(2), 2999) + "\n", None, 12400),
}


@pytest.mark.parametrize("name", LOOPS)
def test_an_endless_loop_is_cut(name):
    unit, kind, by = LOOPS[name]
    head = _words(random.Random(9), 700) + "\n"
    hit = _think(head + unit * (40000 // len(unit)))
    assert hit and (kind is None or hit["kind"] == kind) and hit["at"] <= len(head) + by, hit


def test_a_drifting_loop_is_cut():
    text = "".join(f"Is it 1/{i % 97}? No, that does not give an integer, so I need to reconsider the approach again. Attempt {i}.\n" for i in range(600))
    hit = _think(text)
    assert hit and hit["kind"] == "dense" and hit["at"] <= WINDOW + 600, hit


def test_long_text_that_does_not_loop_is_left_alone():
    assert _think(_words(random.Random(4), 70000), step=64) is None


def test_reply_guard_reports_a_thinking_loop_to_its_caller():
    rg, unit = ReplyGuard(_ThinkParser()), "the same thought again. "
    for i in range(400):
        if res := rg.observe([i], [("reasoning", unit)], was_think=True):
            break
    assert res == "loop" and rg.hit["kind"] == "exact" and rg.hit["at"] < 4400
