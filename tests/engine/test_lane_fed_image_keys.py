# SPDX-License-Identifier: MIT
"""A batch lane of an image request holds the prompt's prefix keys (s.ids), not the ids the model read (s.rids): the next turn looks its state up by keys."""
from types import SimpleNamespace

from kyojin_core.backends.lane_store_mlx import MlxLaneStore

KEYS, REAL = [1, 2, 900, 901, 3], [1, 2, 7, 7, 3]


def _fed(vl, part_ids):
    s = SimpleNamespace(ids=KEYS, rids=REAL, vl=vl)
    ln = SimpleNamespace(s=s, fed=[], pos=0, spec=False, st=None)
    store = MlxLaneStore(SimpleNamespace(spec=False))
    for a, b in ((0, 3), (3, 5)):                                      # two prompt pieces, the image across their edge
        store.fed(ln, part_ids[a:b])
        ln.pos = b
    return ln.fed


def test_image_lane_keeps_the_keys():
    assert _fed([SimpleNamespace(start=2, end=4)], REAL) == KEYS


def test_text_lane_keeps_what_it_read():
    assert _fed(None, KEYS) == KEYS
