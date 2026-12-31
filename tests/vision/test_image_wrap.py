"""Start / end tokens around an image: written where the image is expanded (tower.IMAGE_WRAP), as the model's own processor does, so the pack's chat
template is served as it is."""
import json
from pathlib import Path

import numpy as np

from kyojin_core.chat.base import pack_template, render_jinja
from kyojin_core.graph.vision_towers import WindowTower
from kyojin_core.vision import base as V

TID, START, END = 7, 8, 9


class Tower:
    image_token_id = TID

    def prepare(self, image):
        return V.Prepared(np.zeros((1, 1), np.float32), (1, 2, 2), 4, b"x" * 32)


def vision(wrap):
    v = V.Vision(Tower())
    v.wrap = wrap
    return v, v.plan(np.zeros((2, 2, 3), np.uint8))


def test_expand_puts_the_markers_around_each_image():
    v, p = vision((START, END))
    ids, spans = v.expand([1, TID, 2, TID, 3], [p, p])
    assert v.real_ids(ids) == [1, START, *[TID] * 4, END, 2, START, *[TID] * 4, END, 3]
    assert [(s.start, s.end) for s in spans] == [(2, 6), (9, 13)]                       # the image rows, not the markers


def test_expand_keeps_markers_a_template_already_wrote():
    v, p = vision((START, END))
    assert v.real_ids(v.expand([1, START, TID, END], [p])[0]) == [1, START, *[TID] * 4, END]


def test_expand_without_a_wrap_is_unchanged():
    v, p = vision(None)
    assert v.real_ids(v.expand([1, TID, 2], [p])[0]) == [1, *[TID] * 4, 2]


def test_token_ids_from_the_packs_tokenizer(tmp_path):
    (tmp_path / "tokenizer.json").write_text(json.dumps({"added_tokens": [{"id": 8, "content": "<|image_start|>"}], "model": {"vocab": {"<|image_end|>": 9}}}))
    assert V.token_ids(str(tmp_path), WindowTower.IMAGE_WRAP) == [8, 9]
    assert V.token_ids(str(tmp_path), ("nope",)) == [None]


def test_the_pack_template_is_served_as_it_is():
    raw = (Path(__file__).parents[1] / "server" / "data" / "muse.pack.jinja").read_text()
    assert pack_template(raw) == raw
    out = render_jinja(raw, [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "describe"}]}], None, parts=True)
    assert out.count("<|patch|>") == 1 and "<|image_start|>" not in out                 # the vision side adds them
