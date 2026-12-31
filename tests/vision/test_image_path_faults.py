# SPDX-License-Identifier: MIT
"""Images as agents send them: a screenshot at every turn, long chats, damaged or odd files (toy tower, CPU)."""
import base64
import io

import numpy as np
import pytest

from kyojin_core import vision as V
from kyojin_core.vision import base as VB
from kyojin_core.vision import graph_hook as GH
from kyojin_core.vision.image_cache import ImageCache
from tests.vision.test_contract import TID, img, pack

Image = pytest.importorskip("PIL.Image")


def png(a, **k) -> bytes:
    b = io.BytesIO()
    (a if isinstance(a, Image.Image) else Image.fromarray(a)).save(b, "PNG", **k)
    return b.getvalue()


def load(tmp_path, **k):
    return V.load(pack(tmp_path), "cpu", log=lambda *a: None, **k)


class Ex:
    """the parts of an executor the image hook reads"""
    patch, around, be = None, None, None

    class g:
        nodes = [type("N", (), dict(id="embed", block="embed", weights={}, outs=("h",), ins=("tokens",)))()]


def test_a_chunk_encodes_only_the_images_it_touches(tmp_path):
    """more images in the chat than the row cache holds: a new screenshot must not send all the old ones through the tower again"""
    v = load(tmp_path, cache=ImageCache(max_items=4))
    plans = [v.plan(png(img(8, 8, seed=i))) for i in range(12)]
    _, spans = v.expand([TID] * 12, plans)
    last = spans[-1]
    with GH.applied(Ex(), (spans, last.start), 4) as on:
        assert on
    assert v.stats["encodes"] == 1


def test_pixels_go_once_the_rows_are_there(tmp_path):
    v = load(tmp_path, cache=ImageCache(max_items=1))
    a, b = v.plan(png(img(8, 8))), v.plan(png(img(8, 8, seed=1)))
    first = np.array(v.out(a).rows)
    v.out(b)                                                                          # the cache of one image gives a up
    assert a.prepared.pixels is None and b.prepared.pixels is None and a.n_tokens == 4
    assert np.array_equal(v.out(a).rows, first) and v.stats["encodes"] == 3           # prepared again from the file bytes: the same rows


def test_waiting_pixels_are_bounded(tmp_path, monkeypatch):
    v = load(tmp_path)
    one = v.tower.prepare(img(8, 8)).pixels.nbytes
    monkeypatch.setattr(VB, "PIXEL_BYTES", 3 * one, raising=False)
    plans = [v.plan(png(img(8, 8, seed=i))) for i in range(20)]
    assert sum(p.prepared.pixels.nbytes for p in plans if p.prepared.pixels is not None) <= 3 * one
    assert len({np.array(v.out(p).rows).tobytes() for p in plans}) == 20


def test_a_chat_of_a_hundred_screenshots_prepares_each_one_once(tmp_path):
    v = load(tmp_path)
    calls, real = [], v.tower.prepare
    v.tower.prepare = lambda im: (calls.append(1), real(im))[1]
    files = [png(img(8, 8, seed=i)) for i in range(100)]
    for _turn in range(2):
        for f in files:
            v.plan(f)
    assert len(calls) == 100


def test_one_image_over_the_limit_is_prepared_once(tmp_path, monkeypatch):
    v = load(tmp_path)
    calls, real = [], v.tower.prepare
    v.tower.prepare = lambda im: (calls.append(1), real(im))[1]
    monkeypatch.setattr(VB, "PIXEL_BYTES", 1)
    v.out(v.plan(png(img(8, 8))))
    assert len(calls) == 1


@pytest.mark.parametrize("cache", [None, ImageCache(max_items=4)], ids=["rows", "cache"])
def test_pixels_go_when_the_rows_were_already_there(tmp_path, cache):
    """two users send the same new screenshot at once: each request has its own plan"""
    v, file = load(tmp_path, cache=cache), png(img(8, 8))
    a = v.plan(file)
    v._plans.clear()
    b = v.plan(file)
    v.out(a), v.out(b)
    assert v.stats["encodes"] == 1 and a.prepared.pixels is None and b.prepared.pixels is None


def test_a_16_bit_gray_png_is_not_white():
    ramp = np.tile(np.linspace(0, 65535, 64).astype(np.uint16), (8, 1))
    a = np.asarray(VB.decode_image(png(ramp)))
    assert a.shape == (8, 64, 3) and abs(float(a.mean()) - 127) < 2


def test_a_decompression_bomb_is_refused_from_its_header(monkeypatch):
    monkeypatch.setattr(VB, "MAX_PIXELS", 1000, raising=False)
    VB.decode_image(png(np.zeros((10, 100, 3), np.uint8)))
    with pytest.raises(V.VisionError, match="pixels"):
        VB.decode_image(png(np.zeros((11, 100, 3), np.uint8)))


def data_url(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def server(tmp_path):
    from kyojin_core.server import App
    from tests.server import test_responses_api as T
    from tests.server.fakes import ByteTok, FakeEngine

    class Tok(ByteTok):
        """one token per byte, but the family's image placeholder is one token"""
        def encode(self, text, **k):
            out = []
            for i, part in enumerate(text.split("<|image_pad|>")):
                out += ([TID + 1000] if i else []) + list(part.encode())
            return out

    fam = T._family("qwen")
    fam.vision = load(tmp_path)
    fam.vision.tower.image_token_id = TID + 1000
    app = App(FakeEngine(ctx=1_000_000), Tok(), fam, "toy", log=lambda *a: None)
    app.engine.vision_ok = True
    app.engine.reply = b"ok"
    app._marker_texts = []
    return T.Server(app)


def test_a_damaged_image_in_the_history_does_not_end_the_session(tmp_path):
    good, cut = png(img(8, 8)), png(img(64, 64))[:200]
    call = {"id": "c1", "type": "function", "function": {"name": "Read", "arguments": '{"file_path": "/a.png"}'}}
    past = [{"role": "user", "content": "look"}, {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "shot:"}, {"type": "image_url", "image_url": {"url": data_url(cut)}}]}]
    ask = {"role": "user", "content": [{"type": "text", "text": "see"}, {"type": "image_url", "image_url": {"url": data_url(cut)}}]}
    block = lambda raw: {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(raw).decode()}}
    use = {"role": "assistant", "content": [{"type": "tool_use", "id": "c1", "name": "Read", "input": {"file_path": "/a.png"}}]}
    with server(tmp_path) as s:
        def post(path, **body):
            code, raw = s.post(path, body)
            return code, raw, s.app.engine.submitted[-1] if code == 200 and "count" not in path else None
        code, raw, got = post("/v1/chat/completions", messages=past)
        assert code == 200, raw
        assert b"[image omitted: the server cannot read it" in bytes(got["ids"])
        code, raw, _ = post("/v1/chat/completions", messages=[ask])                    # the user's own upload: told at once ...
        assert code == 400 and "decoded" in raw
        code, raw, _ = post("/v1/chat/completions", messages=[ask, {"role": "user", "content": "never mind"}])      # ... and not again
        assert code == 200, raw
        msgs = [{"role": "user", "content": "look"}, use, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [block(cut), block(good)]}]}]
        code, raw, got = post("/v1/messages", max_tokens=9, messages=msgs)
        assert code == 200, raw
        assert sum(i >= V.VID_BASE for i in got["ids"]) == 4                           # the good one is still seen
        code, raw, _ = post("/v1/messages/count_tokens", messages=msgs)
        assert code == 200 and __import__("json").loads(raw)["input_tokens"] == len(got["ids"])
