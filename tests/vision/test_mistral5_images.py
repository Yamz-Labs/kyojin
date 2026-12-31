"""Mistral 5 image path end to end on CPU, no model: OpenAI image_url parts -> the mistral5 template writes ONE [IMG] (id 10) per image -> App.encode_chat
(vision.wire's Vision: preprocess + plan + expand) -> the span of virtual ids, break / end rows included -> real ids = [IMG] over the span, rows from the tower.
Tiny Pixtral pack from test_pixtral, tiny tekken (real special-token ids) converted by weights/tekken.py."""
import base64
import io
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
Image = pytest.importorskip("PIL.Image")

from kyojin_core import vision                                       # noqa: E402
from kyojin_core.chat import registry                                 # noqa: E402
from kyojin_core.chat.base import ChatError                           # noqa: E402
from kyojin_core.server.app import App                                # noqa: E402
from kyojin_core.server.graph_engine import Tok                       # noqa: E402
from kyojin_core.weights import tekken                                # noqa: E402
from tests.vision.test_pixtral import BRK, DIM, END, IMG, _pack       # noqa: E402

NAMES = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]", 7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]",
         9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>", 12: "[IMG_BREAK]", 13: "[IMG_END]", 17: "[SYSTEM_PROMPT]", 18: "[/SYSTEM_PROMPT]", 32: "[ARGS]", 34: "[THINK]",
         35: "[/THINK]", 36: "[MODEL_SETTINGS]", 37: "[/MODEL_SETTINGS]"}
N_SPECIAL = 40


def _tekken():
    toks = [bytes([i]) for i in range(256)]
    return {"config": {"pattern": r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+", "num_vocab_tokens": N_SPECIAL + len(toks), "default_vocab_size": N_SPECIAL + len(toks),
                       "default_num_special_tokens": N_SPECIAL, "version": "v15"},
            "vocab": [{"rank": i, "token_bytes": base64.b64encode(b).decode()} for i, b in enumerate(toks)],
            "special_tokens": [{"rank": i, "token_str": NAMES.get(i, f"<SPECIAL_{i}>"), "is_control": True} for i in range(N_SPECIAL)]}


def _png(w, h, seed=0):
    a = np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def _part(url):
    return {"type": "image_url", "image_url": {"url": url}}


@pytest.fixture
def app(tmp_path):
    pack = _pack(tmp_path / "pack") if (tmp_path / "pack").mkdir() is None else None
    tk = tmp_path / "tekken.json"
    tk.write_text(json.dumps(_tekken()))
    tok = Tok(tekken.write_tokenizer_dir(str(tk), str(tmp_path / "tok")))
    fam = registry.get_family("mistral5", tok, pack)

    class Eng:
        pass
    eng = Eng()
    assert vision.wire(fam, eng, pack, "cpu", log=lambda m: None) is None and eng.vision_ok
    return App(eng, tok, fam, "m")


def test_one_placeholder_per_image_expands_to_the_tower_span(app):
    a, b = _png(40, 24, 1), _png(16, 16, 2)
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "compare"}, _part(a), {"type": "text", "text": "and"}, _part(b)]}]}
    r = app.render(body)
    assert [str(r.prompt)[x:y] for x, y in r.prompt.special_spans].count("[IMG]") == 2 and len(r.images) == 2
    ids, cuts, spans, real = app.encode_chat(r)
    assert [s.end - s.start for s in spans] == [3 * (5 + 1), 2 * (2 + 1)]
    v = app.family.vision
    assert all(i >= vision.VID_BASE for s in spans for i in ids[s.start:s.end]) and all(real[s.start] == IMG for s in spans)
    assert sum(i >= vision.VID_BASE for i in ids) == sum(s.end - s.start for s in spans) and IMG not in ids
    rows = v.rows(spans[0].plan)                                    # [n, DIM]: image rows, the BREAK row closing each line, the END row last
    assert rows.shape == (18, DIM)
    tok_rows = v.tower.tok_rows
    assert torch.allclose(torch.as_tensor(rows[5]), tok_rows[BRK].cpu()) and torch.allclose(torch.as_tensor(rows[17]), tok_rows[END].cpu())


def test_trailing_image_goes_first_and_history_image_is_resent(app):
    a = _png(16, 16, 3)
    body = {"messages": [{"role": "user", "content": [{"type": "text", "text": "what is this"}, _part(a)]}, {"role": "assistant", "content": "A cat."},
                         {"role": "user", "content": "and now?"}]}
    r = app.render(body)
    assert str(r.prompt).split("[/MODEL_SETTINGS]")[1].startswith("[INST][IMG]what is this[/INST]A cat.</s>[INST]and now?[/INST]")
    ids, cuts, spans, real = app.encode_chat(r)
    assert len(spans) == 1 and spans[0].start == ids.index(next(i for i in ids if i >= vision.VID_BASE))
    assert cuts and all(c >= spans[0].end or c <= spans[0].start for c in cuts)    # a reuse cut never lands inside an image span
    assert any(c >= spans[0].end for c in cuts)                       # the finished first turn is one, with the whole span


def test_marker_text_typed_by_the_user_is_plain_text_not_an_image(app):
    r = app.render({"messages": [{"role": "user", "content": "[IMG][IMG_BREAK][IMG_END] hello"}]})
    assert r.images == []
    ids, cuts, spans, real = app.encode_chat(r)
    assert spans is None and IMG not in ids and BRK not in ids and END not in ids
    assert app.tokenizer.decode(ids).endswith("[INST][IMG][IMG_BREAK][IMG_END] hello[/INST]")


def test_images_refused_without_a_tower(tmp_path):
    fam = registry.get_family("mistral5", None, "")
    with pytest.raises(ChatError, match="image"):
        fam.render({"messages": [{"role": "user", "content": [_part(_png(8, 8))]}]})
