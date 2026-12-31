"""A GGUF served with no tokenizer.json: the tokenizer, the chat template and the stop ids come from the file's metadata (V1 parity: exllamav3/loader/gguf_tokenizer,
the Mac engine's foreign_names.write_gguf_tokenizer). kyojin_core/server/tok_dir.

Golden here: an HF byte-level BPE tokenizer (Qwen2 split regex, NFC, special tokens) written into GGUF metadata the way llama.cpp's converter does (tokens by id, merges
"a b", token types, pre "qwen2", eos / eot ids, chat template) -> the tokenizer built from the metadata encodes / decodes 200 mixed strings like the HF one, renders the
same chat. Real files (Qwen3-0.6B, Qwen3.6-35B, Qwen3.8-27B GGUF vs their HF tokenizers): ~/work/ds41t_tok_golden.py, not in CI (external disk)."""
import json
import os
import random

import numpy as np
import pytest

tokenizers = pytest.importorskip("tokenizers")

from kyojin_core.server import tok_dir as TD  # noqa: E402
from tests.weights import foreign_synth as SY  # noqa: E402

QWEN2_SPLIT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
USER_DEF = ["<think>", "</think>", "<tool_call>", "</tool_call>"]
TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and not enable_thinking %}<think>\n\n</think>\n\n{% endif %}{% endif %}")
PIECES = ["Hello, world!", "  leading spaces", "trailing   ", "tabs\tand\nnewlines\r\n", "1234567890 3.14 -42", "naïve café résumé", "日本語のテキスト。", "中文测试，你好",
          "Привет, мир", "emoji 😀👍🏽 🇫🇷", "e\u0301 vs \u00e9", "def f(x):\n    return x**2", "{\"k\": [1, null]}", "<|im_start|>user\nhi<|im_end|>",
          "<think>\nr\n</think>\n\nanswer", "don't I'm we'll", "CamelCase123 snake_case", "   \n\n  ", "!!!???...", "\u00a0nbsp\u3000wide"]


def _strings(n=200):
    r = random.Random(0)
    out = list(PIECES)
    while len(out) < n:
        out.append(r.choice(["", " ", "\n"]).join(r.choice(PIECES) for _ in range(r.randint(2, 4))))
    return out


def _hf_tokenizer(d):
    """an HF tokenizer.json of the Qwen2 kind, trained on the test strings"""
    from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(QWEN2_SPLIT), behavior="isolated"),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False, trim_offsets=False)])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(_strings() * 3, trainers.BpeTrainer(vocab_size=600, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tok.add_special_tokens(SPECIAL)
    tok.add_tokens([tokenizers.AddedToken(t, normalized=False, special=False) for t in USER_DEF])
    os.makedirs(d, exist_ok=True)
    tok.save(os.path.join(d, "tokenizer.json"))
    json.dump({"chat_template": TEMPLATE, "eos_token": "<|im_end|>"}, open(os.path.join(d, "tokenizer_config.json"), "w"))
    return tok


def _gguf_from_hf(path, tok, **over):
    """the tokenizer.ggml.* metadata llama.cpp's converter writes for a Qwen2 tokenizer.json (convert_hf_to_gguf.py _set_vocab_gpt2 / get_vocab_base)"""
    j = json.loads(tok.to_str())
    vocab = tok.get_vocab(with_added_tokens=True)
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    added = {a["content"]: a for a in j["added_tokens"]}
    types = [(3 if added[t]["special"] else 4) if t in added else 1 for t in toks]
    merges = [m if isinstance(m, str) else " ".join(m) for m in j["model"]["merges"]]
    kv = {"general.architecture": "qwen2", "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen2", "tokenizer.ggml.tokens": toks,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges, "tokenizer.ggml.eos_token_id": vocab["<|im_end|>"],
          "tokenizer.ggml.eot_token_id": vocab["<|endoftext|>"], "tokenizer.ggml.padding_token_id": vocab["<|endoftext|>"],
          "tokenizer.ggml.add_bos_token": False, "tokenizer.chat_template": TEMPLATE, **over}
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    SY.write_gguf(str(path), kv, [("token_embd.weight", (32, 8), "F32", np.zeros((8, 32), np.float32).view(np.uint8))])
    return kv


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(TD, "_CACHE", str(tmp_path / "cache" / "tok"))
    monkeypatch.delenv("KYOJIN_TOKENIZER_DIR", raising=False)
    return tmp_path / "cache"


def test_the_tokenizer_built_from_gguf_metadata_equals_the_hf_one(tmp_path, cache):
    from kyojin_core.chat.qwen import QwenFamily
    from kyojin_core.server.graph_engine import Tok
    hf = str(tmp_path / "hf")
    tok = _hf_tokenizer(hf)
    g = tmp_path / "g" / "m.gguf"
    _gguf_from_hf(g, tok)
    d = TD.tokenizer_dir(str(g))                                                       # no tokenizer.json beside the file, no KYOJIN_TOKENIZER_DIR
    assert d.startswith(str(cache)) and TD.built_from_gguf(d)
    a, b = Tok(hf), Tok(d)
    assert a.tj.get_vocab(with_added_tokens=True) == b.tj.get_vocab(with_added_tokens=True)
    for s in _strings():
        ia = a.encode(s)
        assert b.encode(s) == ia, s
        assert b.decode(ia) == a.decode(ia), s
        assert b.tj.encode(s, add_special_tokens=True).ids == a.tj.encode(s, add_special_tokens=True).ids, s
    assert open(os.path.join(d, "chat_template.jinja")).read() == TEMPLATE
    fa, fb = QwenFamily(a, hf), QwenFamily(b, d)
    for body in ({"messages": [{"role": "user", "content": "Hi"}]},
                 {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}]},
                 {"messages": [{"role": "user", "content": "x"}], "chat_template_kwargs": {"enable_thinking": False}}):
        assert fb.render(body).prompt == fa.render(body).prompt
    assert json.load(open(os.path.join(d, "generation_config.json")))["eos_token_id"] == [a.token_to_id("<|im_end|>"), a.token_to_id("<|endoftext|>")]


def test_inkling2_splits_as_the_model_does_and_keeps_the_file_s_sampling(tmp_path, cache):
    """Muse Glimmer's pre-tokenizer: accented capitals split by case (llama.cpp's [^a-z] does not see them), and the authors' sampling values reach generation_config.json"""
    from tokenizers import Tokenizer
    from kyojin_core.weights.ids.gguf_arch import write_gguf_tokenizer
    kv = _gguf_from_hf(tmp_path / "g" / "m.gguf", _hf_tokenizer(str(tmp_path / "hf")), **{"tokenizer.ggml.pre": "inkling2", "general.sampling.temp": 1.0, "general.sampling.top_k": 64})
    out = tmp_path / "out"
    out.mkdir()
    write_gguf_tokenizer(kv, str(out))
    split = Tokenizer.from_file(str(out / "tokenizer.json")).pre_tokenizer.pre_tokenize_str
    text = "\u00e9t\u00c9 don't 12345 a//\n"
    assert [text[a:b] for _, (a, b) in split(text)] == ["\u00e9t", "\u00c9", " don't", " ", "123", "45", " a", "//\n"]
    gen = json.load(open(out / "generation_config.json"))
    assert gen["temperature"] == 1.0 and gen["top_k"] == 64 and "top_p" not in gen


def test_order_beside_the_pack_then_env_then_gguf_metadata(tmp_path, cache, monkeypatch):
    tok = _hf_tokenizer(str(tmp_path / "hf"))
    g = tmp_path / "g" / "m.gguf"
    _gguf_from_hf(g, tok)
    env = tmp_path / "env"
    _hf_tokenizer(str(env))
    monkeypatch.setenv("KYOJIN_TOKENIZER_DIR", str(env))
    assert TD.tokenizer_dir(str(g)) == str(env)                                      # the env dir wins over the metadata
    tok.save(str(tmp_path / "g" / "tokenizer.json"))
    assert TD.tokenizer_dir(str(g)) == str(tmp_path / "g")                           # a tokenizer.json beside the file wins over both
    assert TD.tokenizer_dir(str(tmp_path / "g")) == str(tmp_path / "g")
    monkeypatch.delenv("KYOJIN_TOKENIZER_DIR")
    os.remove(tmp_path / "g" / "tokenizer.json")
    assert TD.built_from_gguf(TD.tokenizer_dir(str(tmp_path / "g")))                # the directory holding the GGUF, too
    empty = tmp_path / "st"
    empty.mkdir()
    (empty / "model.safetensors").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="KYOJIN_TOKENIZER_DIR"):            # not a GGUF: nothing to build from
        TD.tokenizer_dir(str(empty))


def test_the_build_is_cached_per_file_and_rebuilt_when_the_file_changes(tmp_path, cache):
    tok = _hf_tokenizer(str(tmp_path / "hf"))
    g = tmp_path / "g" / "m.gguf"
    _gguf_from_hf(g, tok)
    d1 = TD.tokenizer_dir(str(g))
    m1 = os.stat(os.path.join(d1, "tokenizer.json")).st_mtime_ns
    assert TD.tokenizer_dir(str(g)) == d1 and os.stat(os.path.join(d1, "tokenizer.json")).st_mtime_ns == m1
    size = os.stat(g).st_size
    edited = TEMPLATE.replace("assistant", "ASSISTANT")                               # same length: same file size, only the mtime tells the files apart
    _gguf_from_hf(g, tok, **{"tokenizer.chat_template": edited})
    assert os.stat(g).st_size == size
    os.utime(g, ns=(os.stat(g).st_atime_ns, os.stat(g).st_mtime_ns + 10 ** 9))
    d2 = TD.tokenizer_dir(str(g))
    assert d2 != d1 and open(os.path.join(d2, "chat_template.jinja")).read() == edited
    assert not [f for f in os.listdir(os.path.dirname(d1)) if f.startswith(".build-")]


def test_an_unmapped_vocabulary_is_refused_by_name(tmp_path, cache):
    from kyojin_core.ext.mlx.foreign_gguf import GgufError
    tok = _hf_tokenizer(str(tmp_path / "hf"))
    g = tmp_path / "g" / "m.gguf"
    _gguf_from_hf(g, tok, **{"tokenizer.ggml.model": "bert"})
    with pytest.raises(FileNotFoundError, match="not mapped.*KYOJIN_TOKENIZER_DIR") as ei:      # the cause by name, and the way out
        TD.tokenizer_dir(str(g))
    assert isinstance(ei.value.__cause__, GgufError)
    assert not os.listdir(cache / "tok") or not [f for f in os.listdir(cache / "tok") if not f.startswith(".")]


def test_mlx_load_meta_serves_a_gguf_without_tokenizer_json(tmp_path, cache):
    """the Mac engine's metadata path (no weights, no mlx): tok_dir from the file, the chat family renders, stops = eos + eot of the file"""
    from kyojin_core.server.mlx_meta import load_meta
    from tests.weights import test_gguf_qwen35 as Q35
    p = tmp_path / "g" / "m.gguf"
    os.makedirs(p.parent)
    Q35._write(p, Q35._hf_qwen35(mtp=False), mtp=False)
    m = load_meta(str(p))
    assert TD.built_from_gguf(m.tok_dir)
    assert m.tokenizer.token_to_id("<|im_end|>") == Q35._tiny_tokenizer_kv()["tokenizer.ggml.eos_token_id"]


def test_torch_load_pack_serves_a_gguf_without_tokenizer_json(tmp_path, cache, monkeypatch):
    """graph_engine.load_pack (cpu = torch_ref) on a GGUF alone: tokenizer + chat family from the metadata, and the file's own stop ids (an eot the chat family
    does not list) are stops"""
    pytest.importorskip("torch")
    from kyojin_core.server.graph_engine import load_pack
    from tests.weights import test_gguf_qwen35 as Q35
    base = Q35._tiny_tokenizer_kv
    eot = len(base()["tokenizer.ggml.tokens"]) - 1                                   # "<think>": a stop only because this file says so
    monkeypatch.setattr(Q35, "_tiny_tokenizer_kv", lambda: {**base(), "tokenizer.ggml.eot_token_id": eot})
    p = tmp_path / "g" / "m.gguf"
    os.makedirs(p.parent)
    Q35._write(p, Q35._hf_qwen35(mtp=False), mtp=False)
    pk = load_pack(str(p), "cpu")
    assert TD.built_from_gguf(pk.tok_dir) and os.path.isfile(os.path.join(pk.tok_dir, "chat_template.jinja"))
    assert {base()["tokenizer.ggml.eos_token_id"], eot} <= pk.eos
    assert pk.tokenizer.encode("<|im_end|>") == [base()["tokenizer.ggml.eos_token_id"]]
