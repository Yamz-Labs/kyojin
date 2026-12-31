"""V1 kyojin-mac's draft-head quantisation on V2's graph MTP head: qspec.load_mtp(quant_bits=4), served by q35mlx.enable_mtp for every safetensors pack,
casts the head to fp16 and nn.quantize's it (affine, group 64, 4 bits): every Linear of the MTP module (fc + the layer's attention / MLP projections) whose
input width divides by the group; norms stay. The draft step then reads ~4x fewer bytes; the verify rows decide the tokens, so the output text is unchanged,
only the acceptance can move (V1's served numerics). GGUF heads (V1 quant_bits=0: kept as decoded) and stored-format linears are left as bound.

The head is quantised to 4 bits (V1).

`MlxDraftHooks` = the MLX side of spec/heads/mtp_head (quantized draft weights and head, lazy-state eval, one pass over N lanes)."""
from kyojin_core.spec.heads import quant_plan as QP

GROUP = 64
BITS = 4


def _stored_dense(W, nm, w) -> bool:
    """a dense array the pack stores as such (tag dense-*): not a GGUF dequant (V1 keeps those), not a stored-format linear"""
    import mlx.core as mx
    if not isinstance(w, mx.array) or w.ndim != 2 or w.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        return False
    bound = getattr(W, "bound", None)
    return True if bound is None else str(bound.get(nm, "")).startswith("dense-")


def quantize(w, bits: int) -> dict:
    """V1: w.astype(fp16) (load_mtp dtype) then mx.quantize(group 64) -> the MLXBackend._linear affine dict (q4mma at <= 8 fp16 rows, as V1's Q4MMA)"""
    import mlx.core as mx
    q, s, b = mx.quantize(w.astype(mx.float16), group_size=GROUP, bits=bits)
    mx.eval(q, s, b)
    return {"fmt": f"affine{bits}", "w": q, "scales": s, "biases": b, "group_size": GROUP}


def head_weights(g, W, extra=(), bits=None):
    """spec/heads/quant_plan.head_weights with this backend's dense test and affine quantiser"""
    return QP.head_weights(g, W, extra=extra, bits=BITS if bits is None else bits, group=GROUP, eligible=_stored_dense, quantize=quantize)


class MlxDraftHooks:
    """the optional MTP layer hooks of spec/heads/mtp_head on MLXBackend"""

    @staticmethod
    def draft_new_state(*a, **kw):
        from kyojin_core.engine import state_kinds  # noqa: F401  (registers the MLX state kinds)
        from .mlx_mla import new_state
        return new_state(*a, **kw)

    draft_layer_weights = staticmethod(head_weights)

    @staticmethod
    def draft_head_q8(weight, vocab, bits: int = 8):
        """the draft's vocab head g64-quantized (dense 1.6 GB bf16 on a 262K vocab = 1.7 ms of a 2.6 ms draft step on Mac Nano), None = as stored"""
        import mlx.core as mx
        if not isinstance(weight, mx.array) or weight.ndim != 2 or weight.shape[-1] % GROUP:
            return None
        if bits != 8 and weight.dtype not in (mx.bfloat16, mx.float16):
            return None
        w = weight[:vocab]
        if bits != 8:
            return quantize(w, bits)
        q, s, b = mx.quantize(w.astype(mx.bfloat16) if w.dtype == mx.float32 else w, group_size=GROUP, bits=8)
        mx.eval(q, s, b)
        return {"fmt": "affine8", "w": q, "scales": s, "biases": b, "group_size": GROUP}

    def draft_head_logits(self, x, qh):
        import mlx.core as mx
        if qh["fmt"] == "affine4":
            return self.lm_head(x, vocab=int(qh["w"].shape[0]), softcap=0.0, weight=qh)
        sc = qh["scales"]
        return mx.quantized_matmul(x.astype(sc.dtype), qh["w"], sc, qh["biases"], transpose=True, group_size=GROUP, bits=8)

    @staticmethod
    def draft_settle(states) -> None:
        import mlx.core as mx
        from kyojin_core.engine.stepper_ops import collect_arrays
        from .mlx_batch_decode import XP
        arrs: list = []
        for st in states:
            collect_arrays(st, arrs, XP.is_dev)
        if arrs:
            mx.eval(*arrs)

    @staticmethod
    def draft_run_lanes(exs, toks, poss, x, out):
        """len(x) // lanes rows per lane, each stateful block on its lane's state (mlx_batch_decode.run_batch_mx)"""
        from types import SimpleNamespace
        from .mlx_batch_decode import run_batch_mx
        return run_batch_mx([SimpleNamespace(ex=e) for e in exs], toks, poss, R=int(x.shape[0]) // len(exs), inputs={"x": x}, out=out)
