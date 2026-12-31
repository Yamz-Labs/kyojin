"""GLM chat render with image parts (chat/glm.py GlmFamily + vision.wire's family.vision): each image part becomes the GLM template's
<|begin_of_image|><|image|><|end_of_image|> in place (the V1 tools/glm/serve.py IMAGE_TRIPLE), the records travel in Rendered.images in
prompt order, and the server's encode_chat expands <|image|> into one slot per vision token between begin / end (V1's layout). Without a
tower (family.vision None) an image part is refused by name, never dropped."""
import base64
import io
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kyojin_core import vision as V  # noqa: E402
from kyojin_core.chat.base import ChatError  # noqa: E402
from kyojin_core.chat.glm import GlmFamily  # noqa: E402

BOI, IMG, EOI = 154830, 154854, 154831                       # GLM-5.3 tokenizer.json ids
SPECIAL = {"<|begin_of_image|>": BOI, "<|image|>": IMG, "<|end_of_image|>": EOI}
TRIPLE = "<|begin_of_image|><|image|><|end_of_image|>"


class Tok:
    """characters -> ord, the three GLM image tags -> their ids (enough to check the expansion)"""

    def encode(self, text):
        out = []
        for piece in re.split("(" + "|".join(map(re.escape, SPECIAL)) + ")", text):
            out.extend([SPECIAL[piece]] if piece in SPECIAL else [ord(c) for c in piece])
        return out


def _png(w=8, h=8, color=(200, 30, 30)):
    Image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _part(url):
    return {"type": "image_url", "image_url": {"url": url}}


class _Marker:
    pass


def test_image_parts_render_the_glm_placeholder_in_place():
    fam = GlmFamily(Tok(), "", None, {})
    fam.vision = _Marker()                                       # any tower: render only reads `is not None`
    a, b = _png(color=(1, 2, 3)), _png(color=(4, 5, 6))
    body = {"messages": [{"role": "system", "content": "Be brief."},
                         {"role": "user", "content": [{"type": "text", "text": "Look: "}, _part(a), {"type": "text", "text": " and "},
                                                      {"type": "image", "source": {"type": "base64", "data": b.split(",", 1)[1]}}, {"type": "text", "text": " differ?"}]}],
            "temperature": 0}
    r = fam.render(body)
    assert f"<|user|>Look: {TRIPLE} and {TRIPLE} differ?<|system|>Reasoning Effort: High<|assistant|>" in r.prompt      # V1 layout: the effort line at the tail
    assert r.prompt.count(TRIPLE) == 2 and "<|system|>Be brief." in r.prompt
    assert r.images == [{"url": a}, {"data": b.split(",", 1)[1]}]  # prompt order, both part spellings
    assert "reminder" not in r.prompt and "omitted" not in r.prompt
    assert all(r.prompt.startswith(c) for c in r.cut_texts)


def test_text_requests_unchanged_and_no_tower_refuses_by_name():
    on, off = GlmFamily(Tok(), "", None, {}), GlmFamily(Tok(), "", None, {})
    on.vision = _Marker()
    text = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
    assert on.render(text).prompt == off.render(text).prompt and on.render(text).images == []
    img = {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}, _part(_png())]}]}
    with pytest.raises(ChatError, match="image_url"):
        off.render(img)


def test_encode_chat_expands_to_v1_layout(tmp_path):
    from kyojin_core.server.app import App
    (tmp_path / "config.json").write_text(json.dumps({"image_token_id": IMG, "vision_config": {
        "model_type": "kyojin_toy", "out_hidden_size": 8, "patch_size": 2, "spatial_merge_size": 2, "temporal_patch_size": 2}}))
    fam = GlmFamily(Tok(), "", None, {})
    eng = SimpleNamespace()
    assert V.wire(fam, eng, str(tmp_path), "cpu", log=lambda *a: None) is None and fam.vision is not None
    r = fam.render({"messages": [{"role": "user", "content": [_part(_png(12, 8)), {"type": "text", "text": "what?"}]}]})
    tok = Tok()
    app = SimpleNamespace(encode=tok.encode, family=fam)
    ids, cuts, spans, real = App.encode_chat(app, r)
    (sp,) = spans
    n = sp.plan.n_tokens
    assert n > 1 and ids[sp.start - 1] == BOI and ids[sp.start + n] == EOI and IMG not in ids
    assert real[sp.start - 1:sp.start + n + 1] == [BOI] + [IMG] * n + [EOI]      # V1: begin + one <|image|> slot per vision token + end
    assert real[:sp.start] + [IMG] + real[sp.start + n:] == tok.encode(r.prompt)  # everything else is the rendered prompt, untouched
