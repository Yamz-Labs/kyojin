# SPDX-License-Identifier: MIT
"""chat/prompt_ids.py: the ids and the cuts of a chat prompt are those of a full encode, on small tokenizers built here (byte-level, metaspace, normalizers,
added tokens with lstrip / rstrip / single_word, tokens that overlap), with special-token text typed by a user and cuts at any character."""
import random
import threading
import types

import pytest

tokenizers = pytest.importorskip("tokenizers")
from tokenizers import AddedToken, Tokenizer, models, normalizers, pre_tokenizers  # noqa: E402

from kyojin_core.chat import prompt_ids  # noqa: E402
from kyojin_core.chat.base import token_cuts  # noqa: E402
from kyojin_core.chat.ds41_render import _join_prompts, _literal_tokenizer, _Prompt, _special  # noqa: E402
from kyojin_core.chat.prompt_ids import PromptEncoder, anchors_of  # noqa: E402
from kyojin_core.server.app import App  # noqa: E402
from kyojin_core.server.tok import Tok  # noqa: E402

BITS = ["ab", " ab", "ab ", "  ", "\n", "a", "b", "é", "e\u0301", "▁", "x", "_", "🙂", "<", "|", ">", "<|", "|>", "<|s|", "\u00a0"]


def bpe(norm=None, pre=None, added=(), byte=True):
    chars = sorted(pre_tokenizers.ByteLevel.alphabet()) if byte else sorted(set("".join(BITS)) | set("<|>su▁é_"))
    vocab = {c: i for i, c in enumerate(["<unk>"] + chars)}
    sp = "Ġ" if byte else "▁"
    merges = [("a", "b"), (sp, "ab"), (sp, sp), ("<", "|"), ("|", ">"), ("ab", "ab")]
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    t = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>", fuse_unk=True))
    if norm is not None:
        t.normalizer = norm
    if pre is not None:
        t.pre_tokenizer = pre
    t.add_special_tokens(list(added) or [AddedToken("<|s|>", normalized=False), AddedToken("<|u|>", normalized=False)])
    return t


def A(text, **kw):
    return AddedToken(text, **{"normalized": False, **kw})


CASES = {
    "byte": lambda: bpe(pre=pre_tokenizers.ByteLevel(add_prefix_space=False)),
    "byte_prefix_space": lambda: bpe(pre=pre_tokenizers.ByteLevel(add_prefix_space=True)),
    "byte_nfc": lambda: bpe(norm=normalizers.NFC(), pre=pre_tokenizers.ByteLevel(add_prefix_space=False)),
    "metaspace_first": lambda: bpe(pre=pre_tokenizers.Metaspace(prepend_scheme="first"), byte=False),
    "metaspace_always": lambda: bpe(pre=pre_tokenizers.Metaspace(prepend_scheme="always"), byte=False),
    "prepend_replace": lambda: bpe(norm=normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")]), byte=False),
    "strip": lambda: bpe(norm=normalizers.Strip(), pre=pre_tokenizers.Whitespace(), byte=False),
    "neighbours": lambda: bpe(pre=pre_tokenizers.ByteLevel(add_prefix_space=False),
                              added=[A("<|s|>"), A("<|u|>", lstrip=True), A("<|v|>", rstrip=True), A("<|w|>", lstrip=True, rstrip=True), A("ab", single_word=True), A("  ")]),
    "overlap": lambda: bpe(pre=pre_tokenizers.ByteLevel(add_prefix_space=False),
                           added=[A("<|s|>"), A("x<|s|>x"), A("<|u|>"), A("|>"), A("<|w|><|w|>"), A(">a>")]),
    "normalized": lambda: bpe(norm=normalizers.NFC(), pre=pre_tokenizers.ByteLevel(add_prefix_space=False), added=[A("<|s|>"), A("<|u|>", normalized=True), A("é", normalized=True)]),
}


def text_of(rnd, tj, n):
    sp = [t.content for t in tj.get_added_tokens_decoder().values()]
    return "".join(rnd.choice(sp) if rnd.random() < 0.3 else rnd.choice(BITS) for _ in range(n))


def app_of(tj, tmp_path):
    tj.save(str(tmp_path / "tokenizer.json"))
    a = App.__new__(App)
    a.tokenizer, a.tok_lock = Tok(str(tmp_path)), threading.Lock()
    return a


@pytest.mark.parametrize("piece,keep", [(1, 1 << 20), (1, 3000), (20, 0), (512, 1 << 20)])      # keep: all, a few pieces, none
@pytest.mark.parametrize("case", sorted(CASES))
def test_ids_and_cuts_of_a_full_encode(case, piece, keep, tmp_path, monkeypatch):
    monkeypatch.setattr(prompt_ids, "PIECE", piece)
    tj, rnd = CASES[case](), random.Random(case)
    app = app_of(tj, tmp_path)
    app.tokenizer.prompt_ids.kept.limit = keep

    def enc(t):
        return tj.encode(t, add_special_tokens=False).ids
    text = proven = 0
    for _ in range(150):
        text = text_of(rnd, tj, rnd.randrange(1, 60)) if rnd.random() < 0.6 or not text else text + text_of(rnd, tj, 8)
        cuts = [text[:rnd.randrange(len(text) + 1)] for _ in range(6)] + [text, "other"]
        ids = enc(text)
        got = app.encode_chat(types.SimpleNamespace(prompt=text, cut_texts=cuts, images=[]))
        assert got == (ids, token_cuts(cuts, ids, enc), None, None)
        p = app.tokenizer.prompt_ids(text)
        for t in cuts:
            c = p.prefix(t) if p is not None else None
            if c is not None:
                proven += 1
                assert c == enc(t)
    assert proven > 500


def test_anchors_are_the_tokens_nothing_can_take():
    assert set(anchors_of(CASES["neighbours"]())) == {"<|s|>"}
    assert set(anchors_of(CASES["overlap"]())) == {"<|u|>"}
    assert anchors_of(bpe(added=[A("<|s|>"), A("b<|")])) == {}         # "b<|s|>": the second one takes the start of the first
    assert set(anchors_of(CASES["normalized"]())) == {"<|s|>"}
    t = CASES["byte"]()
    t.enable_truncation(5)
    assert anchors_of(t) == {}
    t = CASES["byte"]()
    t.encode_special_tokens = True
    assert anchors_of(t) == {}
    t = CASES["byte"]()
    t.model.dropout = 0.1
    assert anchors_of(t) == {}


def test_a_prompt_that_marks_its_control_tokens():
    tj, rnd = CASES["byte"](), random.Random(3)
    read, plain = PromptEncoder(tj), _literal_tokenizer(tj, tj.get_vocab_size(with_added_tokens=False), 2)[0]

    def enc(p):
        out, at = [], 0
        for a, b in p.special_spans:
            out += plain.encode(str(p)[at:a], add_special_tokens=False).ids + [tj.token_to_id(str(p)[a:b])]
            at = b
        return out + plain.encode(str(p)[at:], add_special_tokens=False).ids
    for _ in range(100):
        parts = [_special(rnd.choice(["<|s|>", "<|u|>"])) if rnd.random() < 0.4 else text_of(rnd, tj, 5) for _ in range(12)]
        prompt = _join_prompts(parts)
        got = read(prompt)
        assert got.ids == enc(prompt)
        for k in range(len(parts) + 1):
            t = _join_prompts(parts[:k])
            assert got.prefix(t) == enc(t)
            assert got.locate(t) == (len(enc(t)) if got.ids[:len(enc(t))] == enc(t) else 0)
        assert got.locate(str(prompt)) is None                         # a plain text: its control tokens are not known
        same = enc(_Prompt(str(prompt)))                               # the same text typed by a user: no control token
        assert got.locate(_Prompt(str(prompt))) == (len(same) if got.ids[:len(same)] == same else 0)


def test_the_next_turn_encodes_its_new_text_only(monkeypatch):
    read, sent = PromptEncoder(CASES["byte"]()), []
    monkeypatch.setattr(prompt_ids, "free_encode", lambda tj, t: sent.append(t) or tj.encode(t, add_special_tokens=False).ids)
    turns = ["<|s|>" + "ab x" * 300 + f" {i}" for i in range(20)]
    first = "".join(turns)
    a = read(first)
    assert sent == [first]                                             # nothing kept yet: one encode, not one per piece
    sent.clear()
    b = read(first + "<|u|>new")
    assert sent == ["<|u|>new"] and b.ids[:len(a.ids)] == a.ids
    sent.clear()
    assert b.locate(first) == len(a.ids) and sent == [turns[-1]]       # a cut encodes what follows its last anchor


def test_the_kept_pieces_stay_under_their_limit():
    read = PromptEncoder(CASES["byte"](), keep=20000)
    for i in range(300):
        read("<|s|>" + f"{i} " * 200)
        k = read.kept
        assert k.bytes <= 20000 and k.bytes == sum(k.cost(*x) for x in k.map.items())
    assert 1 < len(read.kept.map) < 300


def test_many_threads_read_the_same_ids():
    tj = CASES["byte"]()
    read, rnd, bad = PromptEncoder(tj, keep=30000), random.Random(5), []
    texts = [text_of(rnd, tj, 2000) for _ in range(8)]
    want = [tj.encode(t, add_special_tokens=False).ids for t in texts]

    def work(seed):
        r = random.Random(seed)
        for _ in range(40):
            i = r.randrange(len(texts))
            if read(texts[i]).ids != want[i] or tj.decode(want[i][:9], skip_special_tokens=False) is None:
                bad.append(i)
    ts = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not bad


def test_other_tokenizers_keep_their_path():
    """a tokenizer without prompt_ids (tests, HF) is encoded as before, under the lock"""
    a = App.__new__(App)
    a.tokenizer, a.tok_lock = types.SimpleNamespace(encode=lambda t: [ord(c) for c in t]), threading.Lock()
    assert a.encode_chat(types.SimpleNamespace(prompt="abcd", cut_texts=["ab", "abcd"], images=[])) == ([97, 98, 99, 100], [2, 3], None, None)
