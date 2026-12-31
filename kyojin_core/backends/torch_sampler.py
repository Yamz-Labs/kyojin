"""Torch-specific sampling helpers for `kyojin_core.spec.sampler`.

Loaded lazily from `spec/sampler.py` only when a torch code path executes so
`kyojin_core.spec.sampler` stays 100% backend-neutral and importable without torch.
"""
from __future__ import annotations

import torch


def seeded_generator(device, seed: int):
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def race_row(V: int, gen):
    """[V] Exp(1): the noise of one draw. argmax(p / race_row) is what torch.multinomial(p, 1, generator=gen) draws on a GPU"""
    return torch.empty(V, device=gen.device).exponential_(1.0, generator=gen)


OPS = "torch"                 # array ops of engine/pick.py
