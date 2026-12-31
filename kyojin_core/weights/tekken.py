"""Mistral `tekken.json` (tiktoken-style byte-level BPE, mistral_common Tekkenizer) -> a HF `tokenizers` tokenizer.json, so a Mistral-native pack
(consolidated*.safetensors + params.json + tekken.json, no tokenizer.json) serves through the same Tok as every other pack.

tekken layout: `special_tokens` (ids 0 .. n_special-1, all control tokens), `vocab` [{rank, token_bytes (base64)}] at id rank + n_special,
`config.pattern` = the pre-tokenisation regex, `config.default_vocab_size` total ids (the vocab is cut to default_vocab_size - n_special ranks).
BPE merges are recovered from the ranks as tiktoken does: the merge of a token = the two-part split that byte-level BPE restricted to ranks below
the token's own gives (the method of transformers' TikTokenConverter). Bytes map to strings through the GPT-2 byte-to-unicode table.
Checked against mistral_common's Tekkenizer by tests/models/test_tekken.py (when the reference package and a tekken.json are present)."""
from __future__ import annotations

import base64
import json
import os


SAMPLING_DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}     # the model card's recommendation: the pack layer of the served sampling defaults (request > flag > pack)


def bytes_to_unicode() -> dict:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def _bpe(ranks: dict, token: bytes, max_rank: int) -> list:
    parts = [bytes([b]) for b in token]
    while True:
        best, idx = max_rank, -1
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and r < best:
                best, idx = r, i
        if idx < 0:
            return parts
        parts = parts[:idx] + [parts[idx] + parts[idx + 1]] + parts[idx + 2:]


def convert(tekken: dict) -> dict:
    """tekken.json content -> tokenizer.json content (dict)"""
    cfg = tekken["config"]
    specials = sorted(tekken["special_tokens"], key=lambda s: s["rank"])
    n_sp = int(cfg.get("default_num_special_tokens", len(specials)))
    if [s["rank"] for s in specials] != list(range(len(specials))) or len(specials) != n_sp:
        raise ValueError(f"tekken: special tokens are not ranks 0..{n_sp - 1}")
    n_vocab = int(cfg.get("default_vocab_size", cfg["num_vocab_tokens"])) - n_sp
    toks = sorted(tekken["vocab"], key=lambda t: t["rank"])[:n_vocab]
    if [t["rank"] for t in toks] != list(range(len(toks))):
        raise ValueError("tekken: vocab ranks are not contiguous")
    raw = [base64.b64decode(t["token_bytes"]) for t in toks]
    ranks = {b: i for i, b in enumerate(raw)}
    b2u = bytes_to_unicode()

    def s(b: bytes) -> str:
        return "".join(b2u[x] for x in b)

    vocab = {s["token_str"]: s["rank"] for s in specials}
    for i, b in enumerate(raw):
        vocab[s(b)] = i + n_sp
    merges = []
    for i, b in enumerate(raw):
        if len(b) < 2:
            continue
        p = _bpe(ranks, b, i)
        if len(p) != 2:
            raise ValueError(f"tekken: token rank {i} {b!r} is not a merge of two lower-ranked tokens ({len(p)} parts)")
        merges.append([s(p[0]), s(p[1])])
    added = [{"id": t["rank"], "content": t["token_str"], "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
             for t in specials]
    return {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": cfg["pattern"]}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None, "end_of_word_suffix": None,
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": True, "vocab": vocab, "merges": merges},
    }


def write_tokenizer_dir(tekken_path: str, out: str) -> str:
    """tokenizer.json + tokenizer_config.json (bos <s>, eos </s>) + generation_config.json (eos, the recommended sampling) of a tekken.json into `out`"""
    with open(tekken_path, encoding="utf-8") as fh:
        tk = json.load(fh)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tokenizer.json"), "w", encoding="utf-8") as fh:
        json.dump(convert(tk), fh, ensure_ascii=False)
    with open(os.path.join(out, "tokenizer_config.json"), "w") as fh:
        json.dump({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>", "pad_token": "<pad>", "add_bos_token": False,
                   "tokenizer_class": "PreTrainedTokenizerFast", "model_max_length": 1 << 20}, fh, indent=1)
    eos = next(s["rank"] for s in tk["special_tokens"] if s["token_str"] == "</s>")
    with open(os.path.join(out, "generation_config.json"), "w") as fh:
        json.dump({"eos_token_id": [eos], "do_sample": True, **SAMPLING_DEFAULTS}, fh, indent=1)
    return out
