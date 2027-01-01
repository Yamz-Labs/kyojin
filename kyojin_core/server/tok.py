# SPDX-License-Identifier: MIT
"""The tokenizer wrapper of every served pack (torch-free, mlx-free)."""
from __future__ import annotations

import json
import os

SPECIAL_KEYS = ("bos_token", "eos_token", "unk_token", "pad_token", "sep_token", "cls_token", "mask_token")


def special_tokens(path) -> dict:
    """{key: text} of the special tokens `path`/tokenizer_config.json names (a string, or an AddedToken dict); {} without a readable file"""
    try:
        with open(os.path.join(path, "tokenizer_config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return {}
    got = {k: v.get("content") if isinstance(v, dict) else v for k, v in ((k, cfg.get(k)) for k in SPECIAL_KEYS)} if isinstance(cfg, dict) else {}
    return {k: v for k, v in got.items() if isinstance(v, str)}


class Tok:
    """tokenizers.Tokenizer with the server's surface: encode without special tokens, decode keeping them"""

    def __init__(self, path):
        from tokenizers import Tokenizer
        self.tj = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        from kyojin_core.chat.prompt_ids import PromptEncoder
        self.prompt_ids = PromptEncoder(self.tj)                       # a chat prompt: its ids + where its text prefixes end in them
        self.special_tokens_map = special_tokens(path)                 # template variables of the chat families, as apply_chat_template passes them:
        self.bos_token = self.special_tokens_map.get("bos_token")      # a rendered prompt is encoded without specials, so {{ bos_token }} is its only BOS
        self.eos_token = self.special_tokens_map.get("eos_token")

    def encode(self, text):
        from kyojin_core.chat.ds41_render import _Prompt, tokenize_prompt
        if isinstance(text, _Prompt):
            return tokenize_prompt(text, self)
        from kyojin_core.chat.prompt_ids import free_encode
        return free_encode(self.tj, text)

    def decode(self, ids):
        return self.tj.decode(list(ids), skip_special_tokens=False)

    def token_to_id(self, t):
        return self.tj.token_to_id(t)

    def id_to_token(self, i):
        return self.tj.id_to_token(i)                              # structured output reads the bytes of a partial-character token from it

    def __len__(self):
        return self.tj.get_vocab_size()

    @property
    def all_special_ids(self):
        """ids of the added tokens marked special (structured output never allows them inside a JSON value)"""
        return [i for i, t in self.tj.get_added_tokens_decoder().items() if getattr(t, "special", False)]      # duck: tokenizers.AddedToken (third-party)
