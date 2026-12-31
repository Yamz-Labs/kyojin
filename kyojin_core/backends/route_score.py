"""MoE router score functions, one rule for every backend: the known names map explicitly, anything else raises (never a silent softmax).

  softmax         softmax over the experts
  sigmoid         sigmoid
  sigmoid_stable  sigmoid; the caller selects with a stable sort (ties -> lowest expert id)
  sigmoid_logit   sigmoid; selection on logits + bias
  sqrtsoftplus    sqrt(softplus(logits)) (DeepSeek-V4.1); selection on score + bias, weights from the unbiased score

One body over the OpTable (`scores(o, ...)`) for mlx and torch. Fused fast paths keep their own guards."""
from __future__ import annotations

SCORES = {"softmax": "softmax", "sigmoid": "sigmoid", "sigmoid_stable": "sigmoid", "sigmoid_logit": "sigmoid", "sqrtsoftplus": "sqrtsoftplus"}


def score_fn(score) -> str:
    """score name -> the score function it applies (softmax | sigmoid | sqrtsoftplus); ValueError naming the score otherwise."""
    fn = SCORES.get(score) if isinstance(score, str) else None
    if fn is None:
        raise ValueError(f"moe_route: unknown score {score!r} (known: {', '.join(SCORES)})")
    return fn


def scores(o, logits, score):
    """fp32 logits [..., E] -> scores, written once over the OpTable `o` (graph/ops.py get_ops)."""
    fn = score_fn(score)
    if fn == "sigmoid":
        return o.sigmoid(logits)
    if fn == "sqrtsoftplus":
        return o.sqrt(o.softplus(logits))
    return o.softmax(logits, -1)
