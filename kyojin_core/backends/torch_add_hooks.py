# SPDX-License-Identifier: MIT
"""Torch hooks for `kyojin_core.add.reference`.

Loaded lazily so `add/reference.py` remains 100% backend-neutral.
"""
from __future__ import annotations

import torch


class TransformersRefImpl:
    """Torch + Hugging Face transformers reference runner backing `add.reference.TransformersRef`."""

    def __init__(self, path, dtype="auto"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).eval()

    def tokenize(self, s):
        return self.tok(s)["input_ids"]

    def logits(self, ids):
        with self.torch.no_grad():
            out = self.model(self.torch.tensor([ids]).to(self.model.device)).logits[0]
        return out.float().cpu().numpy()

    def generate(self, ids, n):
        with self.torch.no_grad():
            out = self.model.generate(
                self.torch.tensor([ids]).to(self.model.device),
                max_new_tokens=n,
                do_sample=False,
            )
        return out[0][len(ids):].tolist()
