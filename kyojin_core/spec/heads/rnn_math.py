# SPDX-License-Identifier: MIT
"""Backend-free maths of the rnn_hidden Markov head, written once over the graph OpTable (mlx and torch call the same function)."""
from __future__ import annotations


def gru_step(ops, state, j, r: int):
    """one low-rank GRU-style step: j = joint projection [3r] -> (new state [r], latent [r])."""
    gt, cd = ops.sigmoid(j[:r]), ops.tanh(j[r:2 * r])
    return cd + gt * (state - cd), ops.tanh(j[2 * r:])
