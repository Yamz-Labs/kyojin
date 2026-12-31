"""MLX MoE routing and expert dispatch over the MLXBackend handle `be` (be.xp, be.km, be.OPS).
Kernels (router select, packed experts, gather_mm) are only reached through be.km / be.packed_kernels."""
from kyojin_core.backend import BlockUnsupported
from kyojin_core.graph import packed_experts as PX
from kyojin_core.graph.logits_op import RouteOp, route_entry
from kyojin_core.graph.weight_cache import held, widened
from kyojin_core.graph.moe_block import combine, experts_entry, indexed_experts, split_act

ROUTER_ROWS = 64            # a single router's row-invariant kernels (rowdot + select) take up to this many rows of a decode / verify pass, past it one matmul
MULTI_ROUTER_ROWS = 16      # several routers: the tiled scores read the weights once per 8 rows, past two tiles the one matmul wins on wide routers
DENSE_MOE_SORT_ROWS = 64    # dense [E, out, in] expert stacks: from this many (row, expert) pairs rows go grouped by expert, below it one gather per pair


def _per_expert(be, v, n):
    """fp32 [n] of the select kernels: a stored vector widened once, or a constant (no bias = 0, a scalar scale) built and evaluated once per backend handle"""
    mx = be.xp
    if isinstance(v, mx.array):
        return widened(be.OPS, v, mx.float32)
    key = ("_rs_const", n, float(v or 0.0))
    hit = be.__dict__.get(key)
    if hit is None:
        hit = mx.full((n,), key[2], dtype=mx.float32)
        try:
            mx.eval(hit)
        except Exception:                                              # inside a trace: not kept
            return hit
        be.__dict__[key] = hit
    return hit


def _select_ok(be, E, k):
    return E <= 1024 and 1 <= k <= min(E, 16) and be.xp.default_device() == be.xp.gpu


class MlxRouter(RouteOp):
    OPS = "mlx"

    def whole(self, c):
        """decode / verify rows: rowdot + router_select (2 launches, V1's default). The former one-launch fusion (last threadgroup selects)
        gave the same bits but ran slower: 1 row 29.3 vs 26.0 us, 4 rows 52.6 vs 28.6 us (M5 Ultra, chained)."""
        mx = self.be.xp
        if c.multi:                                                    # decode / verify rows: sum of the routers' sigmoids + select, one or two launches
            x, w, E, fl = c.x, c.router, c.router.shape[0] // c.n_routers, (mx.float32, mx.bfloat16, mx.float16)
            if (c.score == "sigmoid" and isinstance(w, mx.array) and x.ndim == 2 and 1 <= x.shape[0] <= MULTI_ROUTER_ROWS and 1 <= c.n_routers <= 4 and E >= 1 and _select_ok(self.be, E, c.top_k)
                    and w.dtype in fl and x.dtype in fl and x.shape[1] == w.shape[1] and w.shape[1] % 8 == 0):
                return self.be.km("moe_router_select").rowsel_multi(x, w, _per_expert(self.be, c.bias, E), _per_expert(self.be, c.scale, E), c.n_routers, c.top_k, bool(c.norm))
            return None
        if not (c.score == "sqrtsoftplus" and c.bias is not None and c.eps == 1e-20 and not isinstance(c.scale, mx.array) and isinstance(c.router, mx.array)):
            return None
        from kyojin_core.identity import NativeOnlyError
        try:
            fr = self.be.km("fuse_router")
        except (ImportError, NativeOnlyError):
            return None
        return (fr.route_gemm if fr.route_gemm_ok(c.x, c.router) else fr.route_ref)(c.x, c.router, c.bias, c.top_k, c.norm, c.scale)

    def logits(self, c):
        """fp32 logits of any router (dense, packed, callable)"""
        be, x, router, mx = self.be, c.x, c.router, self.be.xp
        if type(router) is dict:                       # affine4 / affine8 packed router: quantised product on the fp32 rows
            return be._linear(x.astype(mx.float32), router).astype(mx.float32)
        if not isinstance(router, mx.array) and callable(router):    # a quantised router (mlx-lm packs quantise mlp.gate): its own product, as mlx-lm gate(x)
            return router(x).astype(mx.float32)
        if c.multi:
            from kyojin_core.backends.mlx_swa_pool import mm32_rows
            return mm32_rows(x.astype(mx.float32), widened(be.OPS, router, mx.float32).T)      # one fp32 matmul, or the hi / lo split with KYOJIN_FP32_MM=exact
        if c.score in ("softmax", "sigmoid", "sigmoid_stable", "sigmoid_logit") and x.ndim == 2 and x.shape[0] <= ROUTER_ROWS and {x.dtype, router.dtype} <= {mx.float32, mx.float16, mx.bfloat16} and mx.default_device() == mx.gpu:
            return be.km("rowinv").rowdot(x, router, mx.float32)        # decode / verify rows, of one session or several: row-invariant, and 2 launches with the select
        return x.astype(mx.float32) @ widened(be.OPS, router, mx.float32).T

    def epilogue(self, c, lg):
        """the select kernel on the logits"""
        from kyojin_core.backends.route_score import score_fn
        be, mx, k, E = self.be, self.be.xp, c.top_k, int(lg.shape[-1])
        T = int(lg.shape[0]) if lg.ndim == 2 else 0
        mode = 3 if c.score == "sigmoid_logit" else {"sigmoid": 0, "softmax": 1, "sqrtsoftplus": 2}[score_fn(c.score)]
        if c.multi or T < 1 or not _select_ok(be, E, k):
            return None
        inds, wts = be.km("moe_router_select")._kern_select_logits(E, k, mode, bool(c.norm), float(c.eps))(
            inputs=[lg, _per_expert(be, c.bias, E), _per_expert(be, c.scale, E)],
            template=[("NE", E), ("TOPK", k), ("EL", -(-E // 32)), ("MODE", mode), ("NORM", bool(c.norm))],
            grid=(T * 32, 1, 1), threadgroup=(32, 1, 1),
            output_shapes=[(T * k,), (T * k,)], output_dtypes=[mx.uint32, mx.float32],
        )
        return inds.reshape(T, k), wts.reshape(T, k)


def _act_limit(c):
    """the kernels here take the activation limit apart from its name (builder form: 'swiglu_clamp@C')"""
    if isinstance(c.act, str) and c.act.startswith("swiglu_clamp@"):
        c.clamp, c.act = split_act(c.act)[1], "swiglu_clamp"
    return c


def _exl3_object(c):
    return c.down(c.x, c.sel, c.w, act=c.act, clamp=c.clamp, beta=c.beta, linear_beta=c.linear_beta)


def _packed(c):
    down = c.down
    if getattr(down, "packed", False) or callable(down) and c.gate_up is None and c.gate is None and c.up is None and c.gate_up_scale is None and c.down_scale is None:
        return down(c.x, c.sel, c.w)
    return None


def _switch(c):                                                    # GGUF stacked experts (tools/mlx_bind.GgufStack): ForeignSwitchGLU over the three stacks
    if not (hasattr(c.down, "switch") and c.gate is not None and c.up is not None):
        return None
    if c.act == "geglu":
        raise BlockUnsupported("moe_experts: GgufStack ForeignSwitchGLU does not support geglu")
    y = c.down.switch(c.gate, c.up, clamp=c.clamp if c.act == "swiglu_clamp" else 0.0)(c.x, c.sel)
    return combine(c.be.OPS, y, c.w, c.x.dtype)


def _dense(c):
    be, mx = c.be, c.be.xp
    if not (isinstance(c.down, mx.array) and c.down.ndim == 3 and isinstance(c.gate, mx.array) and isinstance(c.up, mx.array)):
        raise BlockUnsupported("moe_experts: pass the packed experts object as down=")
    f = mx.float32 if mx.default_device() == mx.cpu else c.down.dtype
    cache = be.__dict__.setdefault("_dense_moe_t", {})

    def gemv(a, t, idx, rows_per_input, scale=None, grouped=False):
        a = a.astype(f)
        if grouped:
            return mx.gather_mm(a[:, None], t, rhs_indices=idx, sorted_indices=True).squeeze(-2)
        y = mx.gather_mm(a[:, None, None], t, rhs_indices=idx.reshape(-1, rows_per_input))
        return y.reshape(-1, y.shape[-1])
    return indexed_experts(be.OPS, c, gemv, lambda st: (held(cache, (st,), f, lambda: st.astype(f).swapaxes(-1, -2)), None), DENSE_MOE_SORT_ROWS)


EXPERT_KERNELS = {
    "packed": (("any", PX.serve),),
    "exl3_object": (("any", _exl3_object),),
    "*": (("any", _packed), ("any", _switch), ("any", _dense)),
}
route_block, experts = route_entry(MlxRouter), experts_entry(EXPERT_KERNELS, _act_limit)
