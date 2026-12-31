# SPDX-License-Identifier: MIT
"""The kernels of a torch device per catalog block: one class for CUDA (sm_80+) and ROCm (gfx11), two instances. `be.K` of a backend is its instance.
A kernel is an in-tree module (KERNEL_MODULES) or a compiled library (ext/build.LIB_TARGETS); what differs between two devices is a constructor
argument. Same signatures as backends/reference.py, so a parity test is `K.f(...)` vs `reference.f(...)` on identical inputs.

The router, packed expert, head and segmented projection libraries are compiled for the sizes of the weights they meet, one cached build per geometry
(`_sized`); decode entries take T <= 8 rows and are graph capturable (no host sync)."""
from __future__ import annotations

import importlib
import os
import sys
import weakref

import torch

from kyojin_core.graph.moe_plan import FMT_GGUF_NVFP4, FMT_GGUF_Q8_0, GROUPED_PREFILL_ROWS, PROMPT_EXPERT_ROWS

# kernel module -> its package under backends/. Triton modules run on both devices; a module over a compiled library runs where that library builds.
KERNEL_MODULES = {
    "attn_relbias_sink_pf": "rocm.kernels", "glue_depth_mix": "rocm.kernels", "glue_loop_control": "rocm.kernels", "glue_short_conv": "rocm.kernels",
    "glue_loop_misc": "cuda.kernels",
    "router_topk": "rocm.kernels", "moe_gguf_experts": "rocm.kernels",                                           # ext/csrc/*.cu, both compilers
    "dsa_lat_gather_pf": "rocm.kernels", "moe_gguf_experts_pf": "rocm.kernels", "fused_proj": "rocm.kernels",
    "lm_head_rows": "rocm.kernels",                                                                               # .hip: gfx11 matrix instructions
}


def load_external(mod, tag):
    """a kernel module that is not in-tree (KYOJIN_STRIX_KERNELS = its directory): refused under --native-only, recorded in the engine identity otherwise"""
    from kyojin_core import identity
    path = os.environ.get("KYOJIN_STRIX_KERNELS") or ""
    if path and path not in sys.path:
        sys.path.insert(0, path)
    identity.check_native_only(tag, path)
    m = importlib.import_module(mod)
    identity.record_external(tag, path)
    return m


class DeviceKernels:
    def __init__(self, vendor: str, *, hip: bool, wmma_prefill: bool = False, route_plan: bool = False, slice_rows: int = 8):
        """wmma_prefill: the grouped expert prefill of the device is the compiled one (moe_gguf_experts_pf), else the Triton one. route_plan: the router
        launch also builds the experts' union plan. slice_rows: expert rows served as few-row decode launches before the grouped prefill takes over"""
        self.vendor, self.hip, self.route_plan, self.wmma_prefill, self.slice_rows = vendor, hip, route_plan, wmma_prefill, slice_rows
        self._made, self._routers, self._route = {}, {}, None

    # ---- modules and libraries
    def available(self) -> bool:
        """a device of this kind that the kernels are built for is visible"""
        if not torch.cuda.is_available() or bool(getattr(torch.version, "hip", None)) != self.hip:
            return False
        try:
            return self.hip or torch.cuda.get_device_capability(0)[0] >= 8
        except Exception:  # noqa: BLE001
            return False

    def _kern(self, mod):
        pkg = KERNEL_MODULES.get(mod)
        if pkg is None:
            return load_external(mod, f"{self.vendor}/external_kernel")
        return importlib.import_module(f"kyojin_core.backends.{pkg}.{mod}")

    def _sized(self, cls, mod, so=None, **sizes):
        """the wrapper `cls` of kernel module `mod` compiled for `sizes`, made once per geometry; None (said once) where it cannot be built or loaded:
        the caller takes its general path"""
        key = (cls, so, *sorted(sizes.items()))
        if key not in self._made:
            try:
                self._made[key] = getattr(self._kern(mod), cls)(sizes, so)
            except (ImportError, OSError, ValueError, AttributeError) as e:
                print(f"[kyojin] {mod} {sizes}: general path ({type(e).__name__}: {str(e)[:160]})", flush=True)
                self._made[key] = None
        return self._made[key]

    # ---- norm
    def rmsnorm(self, x, weight, eps):
        """x [T, D], weight [D] -> fp32 rms_norm(x) * weight (the portable core in one launch for T <= 8; torch eager otherwise)"""
        if x.dim() == 2 and x.shape[0] <= 8 and x.is_cuda:
            from kyojin_core.ext.portable_glue import try_portable_rmsnorm
            y = try_portable_rmsnorm(x.float(), weight.float(), float(eps))
            if y is not None:
                return y
        from kyojin_core.graph import block_math as BM
        from kyojin_core.graph.ops import get_ops
        return BM.rms_norm(get_ops("torch"), x.float(), weight.float(), eps)

    # ---- attention with rel-bias table, sink and window (Triton flash)
    def bias_table16(self, R, table, extent):
        """prefill rows R [T, heads, RK] @ table[:extent].T -> fp16 [T, heads, extent] (one launch, fp32 products, one rounding)"""
        return self._kern("glue_loop_misc").bias_table16(R, table, extent)

    def attention_relbias_window(self, q, k, v, tab, sinks, pos0, kstart, swa, window, extent, bq=32, bn=32, num_warps=4):
        """prefill / verify rows (T >= 1): bias table, sink, window, far-key fast path"""
        return self._kern("attn_relbias_sink_pf").attn_prefill(q, k, v, tab, sinks, pos0, kstart, swa, window, extent, bq=bq, bn=bn, num_warps=num_warps)

    def attention_relbias_window_lr(self, q, k, v, R, tbl, sinks, pos0, kstart, swa, window, extent, bq=32, bn=32, num_warps=4):
        """attention_relbias_window with the bias low-rank (R [T, nh, RK] @ tbl [RK, extent]) built per tile in the kernel: no [T, nh, extent] table"""
        return self._kern("attn_relbias_sink_pf").attn_prefill_lr(q, k, v, R, tbl, sinks, pos0, kstart, swa, window, extent, bq=bq, bn=bn, num_warps=num_warps)

    def attention_relbias_window_static(self, q, k_new, v_new, kk, vv, tab, sinks, pos, swa, window, extent, bq=16, bn=32, num_warps=4, ring=False, gate=None):
        """over a static KV store at device positions `pos` (no host sync, graph capturable); gate: output *= sigmoid(gate)"""
        kw = {} if gate is None else {"gate": gate}
        return self._kern("attn_relbias_sink_pf").attn_static(q, k_new, v_new, kk, vv, tab, sinks, pos, swa, window, extent, bq=bq, bn=bn,
                                                              num_warps=num_warps, ring=ring, **kw)

    # ---- depth mix, loop controller, short conv (Triton)
    def depth_mix_fused(self, states, query):
        mx = self._kern("glue_depth_mix")
        return mx.mix(states, query, decode=mx.direct_ok(states, query))

    def depth_mix_prefill(self, states, query, eps=1e-6):
        return self._kern("glue_depth_mix").mix(states, query, eps=eps)

    @staticmethod
    def _ctrl_weights(down, gain, forget, cache):
        """bf16 contiguous copies of the three controller matrices, made once per triple (the sources held beside them)"""
        src = (down, gain, forget)
        key = (*(m.data_ptr() for m in src), down.shape, down.device)
        hit = cache.get(key)
        if hit is None or any(a is not b for a, b in zip(hit[0], src)):
            hit = cache[key] = (src, tuple(m.to(torch.bfloat16).contiguous() for m in src))
        return hit[1]

    def loop_control_fused(self, cur, msg, down, gain, forget, cache):
        out = torch.empty(cur.shape, dtype=torch.float32, device=cur.device)
        return self._kern("glue_loop_control").control_fused(cur.float().contiguous(), msg.float().contiguous(),
                                                             *self._ctrl_weights(down, gain, forget, cache), out)

    def loop_control_prefill(self, cur, msg, down, gain, forget, cache, eps=1e-6):
        return self._kern("glue_loop_control").control_prefill(cur, msg, *self._ctrl_weights(down, gain, forget, cache), eps=eps)

    def conv_prefill(self, x, ring_slice, taps, pos0: int, dyn=None):
        return self._kern("glue_short_conv").conv_prefill(x, ring_slice, taps, pos0, dyn=dyn)

    # ---- router, experts on raw stored bytes, head (compiled libraries)
    def moe_route(self, x, router, bias, *, top_k, score, norm, scale, eps):
        """T <= 8 rows: score(x @ R^T), top-k by score + bias, weights = the selected scores (renormalised) * scale, one launch
        -> (sel int64 [T, k] in selection order, wt fp32 [T, k]) | None = this router has no such kernel"""
        t = self._routers.get((id(router), id(bias), top_k, score))
        if t is None or t[0] is not router or t[1] is not bias or t[2] != router._version:
            t = self._router(router, bias, top_k, score)
        r = t[3]
        if r is None or x.shape[0] > 8:
            return None
        x = x.contiguous()
        if x.dtype != torch.float16 or x.data_ptr() % 16:                    # 16-bit stream rows are read in place
            x = x.float()
        sel, wt, plan = r.launch(x, t[4], t[5], score, norm, scale, eps, self.route_plan)
        if plan is not None:    # built by the same launch (same maths as gmoe_plan): handed to moe_experts_decode when it gets these exact tensors
            self._route = (weakref.ref(sel), weakref.ref(wt), sel._version, wt._version, plan)
        return sel, wt

    def _router(self, router, bias, top_k, score):
        """(router, bias, version, the wrapper of its geometry | None, both weights as the launch reads them), checked once per weight"""
        E, D = (int(n) for n in router.shape)
        r = self._sized("RouterTopk", "router_topk", D=D, E=E, K=int(top_k)) if self._kern("router_topk").takes(score, top_k, E, D) else None
        if len(self._routers) >= 1024:
            self._routers.clear()
        ws = (None, None) if r is None else r.weights((router if router.dtype in (torch.bfloat16, torch.float16) else router.float()).contiguous(), None if bias is None else bias.float().reshape(-1).contiguous())
        t = self._routers[id(router), id(bias), top_k, score] = (router, bias, router._version, r, *ws)
        return t

    def _taken_plan(self, sel, wt):
        """the plan of the last moe_route launch if sel / wt are its untouched outputs, else None (the experts rebuild it)"""
        r, self._route = self._route, None
        return r[4] if r is not None and r[0]() is sel and r[1]() is wt and r[2:4] == (sel._version, wt._version) else None

    @staticmethod
    def _sel32(sel):
        t = getattr(sel, "_i32", None)
        return t[0] if t is not None and t[1] == sel._version else sel.to(torch.int32).contiguous()

    def _experts(self, D: int, FF: int, k: int):
        return self._sized("GgufMoeExperts", "moe_gguf_experts", D=D, FF=FF, K=k) if D % 16 == 0 and FF % 16 == 0 and 1 <= k <= 32 else None

    def expert_rows(self, D: int, FF: int, k: int, q8: bool) -> int:
        """rows one decode launch takes at this expert geometry, 0 = no kernel (block windows of the format, no compiler)"""
        ex = self._experts(D, FF, k)
        return 0 if ex is None else ex.max_rows(q8)

    def prefill_takes(self, D: int, FF: int, k: int) -> bool:
        if not self.wmma_prefill:
            return True                                                                                     # Triton: compiled for its arguments
        return self._kern("moe_gguf_experts_pf").takes(D, FF, k) and self._sized("GgufMoeExpertsPF", "moe_gguf_experts_pf", D=D, FF=FF, K=k) is not None

    def moe_experts_decode(self, x, sel, wt, gu, dn, s_gu, s_dn, beta, lb, q8=False):
        """T <= 8 rows on the raw GGUF expert bytes (NVFP4 gu [E, 2F, rowbytes], dn [E, D, rowbytes]; q8 = Q8_0), situ activation (beta / lb), grouped by
        expert over the rows, fp32 accumulation -> [T, D] fp32"""
        plan = self._taken_plan(sel, wt)
        return self._experts(int(dn.shape[1]), int(gu.shape[1]) // 2, int(sel.shape[1])).moe_nvfp4(
            x.float().contiguous(), self._sel32(sel), wt.float().contiguous(), gu, dn, s_gu, s_dn, beta, lb, q8=q8, plan=plan)

    def moe_experts_prefill(self, x, sel, wt, gu, dn, s_gu, s_dn, beta, lb, q8=False, *, so=None, fmt=None, gsc=None, dsc=None, inter=False, scratch=None):
        """T > 8 rows, grouped by expert: raw NVFP4 / Q8_0 bytes (matrix unit up to PROMPT_EXPERT_ROWS, else Triton up to GROUPED_PREFILL_ROWS, else one decoded
        expert at a time) or ModelOpt NVFP4 (fmt 2: nibbles + e4m3 scale planes gsc / dsc, gate / up rows interleaved if `inter`). so = an explicit library (recorded as external unless it is an in-tree build)"""
        kw = dict(fmt=fmt, gsc=gsc, dsc=dsc, inter=inter)
        if not self.wmma_prefill:
            from kyojin_core.backends.gguf_nvfp4_moe import moe_prefill_gguf, moe_prefill_gguf_triton, moe_prefill_raw
            if fmt is None:
                kind = FMT_GGUF_Q8_0 if q8 else FMT_GGUF_NVFP4
                y = moe_prefill_raw(x, sel, wt, gu, dn, s_gu, s_dn, beta, lb, q8=q8, inter=inter) if x.shape[0] <= PROMPT_EXPERT_ROWS[kind] else None
                if y is not None:
                    return y
                if x.shape[0] > GROUPED_PREFILL_ROWS[kind]:     # past it, one expert at a time wins
                    return moe_prefill_gguf(x.float().contiguous(), sel, wt.float().contiguous(), gu, dn, s_gu, s_dn, beta, lb, q8=q8, scratch=scratch)
            return moe_prefill_gguf_triton(x.float().contiguous(), sel, wt.float().contiguous(), gu, dn, s_gu, s_dn, beta, lb, q8=q8, **kw)
        if so is not None:
            from kyojin_core.ext.build import build_dir
            if not os.path.realpath(so).startswith(os.path.realpath(build_dir(self.vendor)) + os.sep):
                from kyojin_core import identity
                identity.record_external(f"{self.vendor}/explicit_so", so)
        run = self._sized("GgufMoeExpertsPF", "moe_gguf_experts_pf", so, D=int(dn.shape[1]), FF=int(gu.shape[1]) // 2, K=int(sel.shape[1]))
        return run.moe(x, self._sel32(sel), wt, gu, dn, s_gu, s_dn, beta, lb, q8, **kw)

    def lm_head_decode(self, x, W, fmt, vocab, softcap):
        """x [T, D]; W = device uint8 Q8_0 bytes (fmt 'q8_0') or a bf16 [>= vocab, D] tensor (fmt 'bf16') -> (softcapped) logits [T, vocab] fp32 | None"""
        D = int(x.shape[1])
        h = self._sized("LmHeadRows", "lm_head_rows", D=D) if self._kern("lm_head_rows").takes(fmt, D, int(x.shape[0])) else None
        return None if h is None else h.run(fmt, x.float().contiguous(), W, vocab, softcap)[0]

    # ---- segmented projections (fused_proj)
    def segmented(self, K: int, T: int = 1):
        """the segmented projection launch for rows of width K, None = not a width / row count it takes"""
        key = ("seg", K, T)
        r = self._made.get(key, self)
        if r is self:
            r = self._made[key] = self._sized("FusedProj", "fused_proj", K=int(K)) if self._kern("fused_proj").takes(int(K), T) else None
        return r

    def linear_bf16_multi(self, x, ws, cache, xround=None, out=torch.float32):
        """x [T, K] (fp32 / fp16 / bf16, contiguous or not) through bf16 weights [N, K] over the SAME rows in ONE launch -> fresh tensors in `out` (fp32, fp16) | None.
        T <= 8, or an even T <= 16: two halves of rows as two inputs of the launch (a row's bits depend neither on T nor on its place).
        xround=torch.bfloat16: x is rounded to bf16 in the kernel's stage (= x.to(bf16) then the widening, without the cast copy)"""
        T, K = (int(n) for n in x.shape)
        halves = 2 if 8 < T <= 16 and T % 2 == 0 else 1
        t = T // halves
        ap = self._kern("fused_proj")
        run = self.segmented(K, t)
        if run is None or halves * len(ws) > ap.MAXSEG:
            return None
        x, segs = x.contiguous(), []
        keys = [(w.data_ptr(), tuple(w.shape)) for w in ws]
        outs = {k: (w, torch.empty((T, w.shape[0]), dtype=out, device=x.device)) for k, w in zip(keys, ws)}      # a weight asked twice is one segment
        for h in range(halves):
            for k, (w, y) in outs.items():
                key = (*k, h)
                seg = cache.get(key)
                if seg is None:
                    seg = cache[key] = ap.Seg(w.contiguous(), None, w.shape[0], K, h, ap.F_BF, 1.0, "lin")
                    seg.src = w                                   # held: no other weight at this address
                seg.out = y[h * t:(h + 1) * t]
                segs.append(seg)
        run.run(segs, [x[:t], x[t:] if halves == 2 else None, None], t, round_to=xround)
        for seg in segs:
            seg.out = None                                        # the cached descriptor keeps no output of the pass
        return [outs[k][1] for k in keys]


CUDA = DeviceKernels("cuda", hip=False, slice_rows=40)
ROCM = DeviceKernels("rocm", hip=True, wmma_prefill=True, route_plan=True)
