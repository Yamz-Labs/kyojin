"""Multi-stream (mHC) and latent-MoE ops for the MLX backend, pure mx (no kyojin_mlx kernel): mHC gates with eps_mode outside_sqrt, hc head eps mode, round_sigmoid gate, situ dense MLP,
two-router top-k with a per-expert scale, latent MoE with latent_norm, VHA post-mix, multimax. Anything outside these attrs falls through to the
next class in the MRO (the served / kyojin_mlx path). Checked against torch_ref (tests/ernie55/test_ops.py)."""
from __future__ import annotations


def _mx():
    import mlx.core as mx
    return mx


from kyojin_core.graph import block_math as _BM
from kyojin_core.graph.moe_block import LatentMoeBlocks
from .mlx_dense_ops import dense_g16


PF_ELEMS = 1 << 20          # prompt-chunk activations (>= 1M elements): the cast / sigmoid / multiply chain is ONE compiled elementwise kernel (3 streams) instead of 4-5 passes

sigmoid_gate = _BM.make_sigmoid_gate("mlx", compile_fn=lambda f: _mx().compile(f, shapeless=True), min_elems=PF_ELEMS)
_sg_eager = sigmoid_gate.eager
_SG_FUSED = sigmoid_gate.fused_cache


def mm_w16(x, w):
    """x @ w.T for an fp32 activation against a 16-bit weight, the way `_linear` runs a dense array: x is cast to the weight dtype and the product comes back as fp32.
    A plain fp32 x @ bf16 w.T makes MLX convert the whole weight to fp32 first (GEMV 98 us instead of 17 us for a 2048 x 4096 matrix, 170 vs 990 GB/s on M5 Ultra). The 16-bit
    GEMV rounds its output to 16 bits, which a bf16 reference does too (a hi + lo split of x does not help: the output rounding dominates). Few rows only (decode);
    other shapes / dtypes: the plain product."""
    from kyojin_core.ext.mlx import dense_rows as _dense_rows
    mx = _mx()
    if (x.dtype == mx.float32 and x.ndim == 2 and x.shape[0] <= 8 and w.dtype in (mx.bfloat16, mx.float16)):
        return _dense_rows.mm(x.astype(w.dtype), w).astype(mx.float32)
    return _dense_rows.mm(x, w)


class MlxHcMoeOps(LatentMoeBlocks):
    def _latent_ops(self, x, latent_in, latent_norm):
        """a plain array: the one-row route of a dense weight, else mm_w16; any other: the backend's stored-format linear (trellis / fp8 / GGUF); the norm of 16-bit rows in one launch, not three"""
        mx = _mx()
        def norm(r, w, eps):
            return mx.fast.rms_norm(r, w, eps) if r.dtype == w.dtype and r.dtype in (mx.float16, mx.bfloat16) else _BM.rms_norm(self.OPS, r, w, eps)
        def lin(a, m):
            if not isinstance(m, mx.array):
                return self._linear(a, m)
            y = dense_g16(self, a, m) if a.dtype == m.dtype else None
            return mm_w16(a, m) if y is None else y
        return lin, norm

    def _slot_norm(self, x, sel, latent_norm, experts):
        """decode rows of the stored stacks whose pairs come in the stream's type: slot sum + norm in one launch"""
        mx = _mx()
        from kyojin_core.graph.moe_block import DECODE_ROWS, relu2_limit
        from kyojin_core.graph.packed_experts import is_packed
        from kyojin_core.ext.mlx import gpu_port_glue as G
        from .mlx_moe_experts import StoredRows
        up, dn = experts.get("up") if experts.get("gate_up") is None else experts["gate_up"], experts.get("down")
        if not (is_packed(up) and is_packed(dn) and x.ndim == sel.ndim == 2 and x.shape[0] <= DECODE_ROWS and relu2_limit(experts.get("act")) and mx.default_device() == mx.gpu
                and x.dtype == latent_norm.dtype and StoredRows.reads(up, dn, x.dtype, sel.size) and dn.n_out <= 4096 and dn.n_out % 4 == 0):
            return None
        return lambda y, w, weight, eps: G.slot_sum_norm(y.reshape(-1, dn.n_out), w.astype(mx.float32), weight, eps)


BLOCKS = {
    "vha_postmix": "mx (I + V U^T) @ heads",
    "logit_multimax": "mx relu chain, every op in the logits dtype",
}
