"""Reserved image markers in user text are broken before the template (V1 @JoaoFay parity), generic from the pack config; image refusals name why:
text pack -> no refusal; vision_config without a tower -> by-name refusal; --no-vision -> refusal naming the flag."""
import json
import threading

import pytest

from kyojin_core.chat.family_base import FamilyBase
from kyojin_core import vision as V
from kyojin_core.server.app import App, ChatError
from kyojin_core.vision import markers as M


def pack(tmp_path, **cfg):
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return str(tmp_path)


def test_marker_ids_come_from_config_keys(tmp_path):
    p = pack(tmp_path, image_token_id=7, vision_start_token_id=8, vision_end_token_id=9, video_token_id=10, eos_token_id=1, hidden_size=64,
             text_config={"image_start_token_id": 11, "pad_token_id": 0}, vision_config={"model_type": "x", "boi_token_id": 12})
    assert M.marker_token_ids(p, extra=(3,)) == [3, 7, 8, 9, 10, 11, 12]


def test_escape_breaks_markers_everywhere_but_image_parts():
    img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,<|image_pad|>"}}
    msgs = [{"role": "user", "content": ["see <|image_pad|>", {"type": "text", "text": "a<|vision_start|>b"}, img]},
            {"role": "assistant", "content": "x <|image_pad|>", "tool_calls": [{"function": {"arguments": "<|image_pad|>"}}]},
            {"role": "user", "content": "clean"}]
    out = M.escape(msgs, ["<|image_pad|>", "<|vision_start|>"])
    flat = json.dumps(out, ensure_ascii=False)
    assert flat.count("<|image_pad|>") == 1                                # only the image part's url survives untouched
    assert out[0]["content"][2] is img and out[2] is msgs[2]
    assert out[0]["content"][0] == "see <\u200b|image_pad|>" and msgs[0]["content"][0] == "see <|image_pad|>"      # a copy


def test_escape_is_a_noop_without_markers():
    m = [{"role": "user", "content": "<|image_pad|>"}]
    assert M.escape(m, []) is m


class Tok:
    def decode(self, ids):
        return {7: "<|image_pad|>", 8: "<|vision_start|>", 5: "a"}[ids[0]]


def app(vision):
    a = App.__new__(App)
    a.tokenizer, a.tok_lock = Tok(), threading.Lock()
    a._marker_texts = None
    a.family = type("F", (FamilyBase,), {"vision": vision})()
    return a


def test_app_escapes_for_a_vision_family_only():
    body = {"messages": [{"role": "user", "content": "<|image_pad|>hi"}]}
    v = type("V", (), {"marker_ids": [7, 8, 5]})()
    got = app(v)._escape_markers(body)["messages"][0]["content"]
    assert got == "<\u200b|image_pad|>hi" and body["messages"][0]["content"] == "<|image_pad|>hi"
    assert app(None)._escape_markers(body) is body                       # text model / --no-vision: untouched


def test_wire_refusals(tmp_path):
    fam, eng = type("F", (), {"vision": None})(), type("E", (), {"vision_ok": False, "vision_off": None})()
    assert V.wire(fam, eng, pack(tmp_path / "t" if (tmp_path / "t").mkdir() is None else tmp_path, hidden_size=8), "cpu", log=lambda *a: None) is None
    d = tmp_path / "v"
    d.mkdir()
    p = pack(d, vision_config={"model_type": "no_such_tower"})
    why = V.wire(fam, eng, p, "cpu", log=lambda *a: None)
    assert "not available" in why and "no_such_tower" in why and not eng.vision_ok and fam.vision is None
    assert "--no-vision" in V.wire(fam, eng, p, "cpu", log=lambda *a: None, off=True)


def test_render_refuses_images_by_name_when_off():
    a = app(None)
    a.vision_off = "image input is off: the server was started with --no-vision"
    with pytest.raises(ChatError, match="--no-vision"):
        a.render({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:x"}}]}]})
