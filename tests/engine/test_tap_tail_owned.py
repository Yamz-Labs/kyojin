# SPDX-License-Identifier: MIT
"""A retained snapshot's tap tail holds its own rows only, never the buffer they were sliced from."""
import numpy as np

from kyojin_core.engine.prompt_read import tap_tail_add, tap_tail_owned


def test_owned_tail_does_not_reference_its_source():
    piece = np.arange(4096 * 4).reshape(4096, 4)                       # the taps of a whole prefill piece
    tail = tap_tail_add(None, piece, 0, 128)
    assert np.shares_memory(tail[1][0], piece)                         # the live tail is a slice: the whole piece stays alive
    base, chunks, tot = tap_tail_owned(tail)
    assert (base, tot, len(chunks)) == (4096 - 128, 128, 1)
    assert not np.shares_memory(chunks[0], piece) and np.array_equal(chunks[0], piece[-128:])


def test_owned_tail_keeps_the_chunk_boundaries():
    piece = np.arange(40).reshape(10, 4)
    tail = tap_tail_add(tap_tail_add(None, piece[:6], 0, 8), piece[6:], 6, 8)
    base, chunks, tot = tap_tail_owned(tail)
    assert (base, tot, [len(c) for c in chunks]) == (2, 8, [4, 4]) and np.array_equal(np.concatenate(chunks), piece[2:])
    assert not any(np.shares_memory(c, piece) for c in chunks)
    assert tap_tail_owned(None) is None
