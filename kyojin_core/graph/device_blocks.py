# SPDX-License-Identifier: MIT
"""Block bodies shared by the GPU device backends: capture gate, ring short-conv, static-KV windowed attention.

A backend mixes these in and provides the device array library `xp` and the kernel launches as hooks; nothing here names a device library.
  CaptureGate      _capture_env_ok(), _capture_multi_ok()
  RingShortConv    _conv_launch(), _ref_call(), K.conv_prefill()
  StaticWindowKv   _attn_decode(), _attn_prefill()
"""
from __future__ import annotations

from kyojin_core.backend import BlockUnsupported
from kyojin_core.backends import caps, plan_verdict
from kyojin_core.backends.common import make_stream_dtype
from kyojin_core.ext.mlx import flags as _flags
from kyojin_core.engine.kv_ring import LowRankBias, ensure_static_kv, write_window_kv
from kyojin_core.graph import block_math as BM, conv_ring as CR
from kyojin_core.graph.arena import ArenaStates, fp16_store
from kyojin_core.graph.poshint import host_pos0
from kyojin_core.kv import qc_static as QC


STREAM_DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


class CaptureGate:
    """the whole-step capture verdict from the weights plan (_weights_graph_ok), the graph plan and the environment"""

    def capture_safe(self) -> bool:
        """the T == 1 step has no host sync and no shape change (static KV, device positions): captured as one device graph"""
        return bool(getattr(self, "_weights_graph_ok", True) and self._capture_env_ok())

    def capture_safe_for(self, graph) -> bool:
        """a capture of `graph` that is not the trunk (MtpDrafter's fill + chain under the MTP graph), judged on that graph's OWN
        plan_weights verdict with the trunk's node-kind and env conditions. A graph not planned yet: False."""
        return bool(plan_verdict.verdict(self, graph)) and self._capture_env_ok() and self._capture_multi_ok()

    def _capture_multi_ok(self) -> bool:
        return True


class RingShortConv:
    """short_conv on the position-indexed ring state shared by the 4 streams of one application (column offset `off`): T <= 8 rows = one
    decode launch, more rows = the prefill kernel, any other shape = the reference over a history read from the same ring (rows written back)."""

    conv_ring_native = True      # its short_conv reads the ring state itself (graph/span_walk)

    def _conv_prefill(self, x, ring, taps, p, dyn):
        return self.K.conv_prefill(x, ring, taps, p, dyn=dyn)

    def short_conv(self, x, *dyn, k, channels, dynamic, off, heads, taps, state):
        T, C = x.shape
        taps = CR.conv_taps(taps, k, C)
        if k > 17:                                                # more history than the 16 ring rows: the reference keeps its own
            return self._ref_call("short_conv", x, *dyn, k=k, channels=channels, dynamic=dynamic, off=off, heads=heads, taps=taps, state=state)
        CR.ensure_ring(self.xp, state, x.device)
        ring, pn = state["ring"], state["p"]
        cur_pos = getattr(self, "_cur_pos", None)
        have_pos = cur_pos is not None and hasattr(cur_pos, "numel") and cur_pos.numel() > 0
        kernel_shape = caps.on_accel(x) and k == 4 and C > 0 and C % 128 == 0
        if not caps.capturing():
            state["_tap_ok"] = 1                                     # a prompt slice reads past its prefix marks: the ring is copied at each
            if state.get("_tap_req"):
                CR.tap_marks(state, x, off, C, host_pos0(self, cur_pos) if have_pos else pn.get(off, 0), k)
        if kernel_shape and T <= 8:
            d = dyn[0].reshape(T, heads, k) if dynamic else None
            if have_pos and caps.on_accel(cur_pos):
                if not caps.capturing():
                    pn[off] = host_pos0(self, cur_pos) + T
                return self._conv_launch(x, taps, state, off, 0, d, cur_pos.reshape(-1)[:1])   # the kernel loads the device position: no cast launch
            p = pn.get(off, 0)
            pn[off] = p + T
            return self._conv_launch(x, taps, state, off, p, d, None)
        p = host_pos0(self, cur_pos) if have_pos else pn.get(off, 0)
        pn[off] = p + T
        if kernel_shape:
            return self._conv_prefill(x, ring[:, off:off + C], taps, p, dyn[0].reshape(T, heads, k) if dynamic else None)
        hist = CR.ring_history(self.xp, ring, state["spec"]["channels"], off, C, p, k, x.device)
        y = self._ref_call("short_conv", x, *dyn, k=k, channels=channels, dynamic=dynamic, off=off, heads=heads, taps=taps,
                           state={"spec": state["spec"], "hist": hist})
        CR.ring_store(self.xp, ring, x, off, C, p, x.device)
        return y


class StaticWindowKv:
    """attention over the static fp16 store {kk, vv: [n_kv, cap, hd], n: rows written (host int)}: row j = position j of the sequence (a session
    starts at 0). T <= 8 (decode / verify): one launch writes and attends (device positions, no host sync, capture-safe). Longer rows (prefill):
    rows [pos0, pos0 + T) are written, then the flash kernel reads the live slice."""

    def _static_kv_attend(self, q, k_new, v_new, tab, sinks, pos, *, n_head, n_kv, head_dim, swa, window, ext, state, gate, decode_ok=True):
        T = q.shape[0]
        capturing = caps.on_accel(q) and caps.capturing()
        ring = swa and bool(state.get("_ring") or state.get("kk") is None)          # SWA ring (#84): window + slack rows, fixed at first allocation
        device_pos = hasattr(pos, "numel") and caps.on_accel(pos)
        if decode_ok and T <= 8 and device_pos:
            if not capturing:
                pos0 = host_pos0(self, pos)
                ensure_static_kv(state, self.xp, n_kv, head_dim, pos0 + T, window, ring, q.device)
            o = self._attn_decode(q, k_new, v_new, tab, sinks, pos, state, n_head=n_head, n_kv=n_kv, head_dim=head_dim, swa=swa, window=window,
                                  ext=ext, gate=gate)
            if not capturing:
                state["n"] = pos0 + T
            return o
        pos0 = host_pos0(self, pos) if hasattr(pos, "numel") else int(state.get("n", 0))
        ensure_static_kv(state, self.xp, n_kv, head_dim, pos0 + T, window, ring, q.device)
        kk, vv, lo = write_window_kv(state, self.xp, k_new.reshape(T, n_kv, head_dim), v_new.reshape(T, n_kv, head_dim), pos0, window, swa)
        return self._attn_prefill(q, kk, vv, tab, sinks, pos0, lo, n_head=n_head, head_dim=head_dim, swa=swa, window=window, ext=ext)


# ---------------------------------------------------------------- attention with rel-bias + sink over the static store
def _fused_gate_ok(xp, q, pos, gate, n_head, head_dim) -> bool:
    """the decode launch can multiply by sigmoid(gate) itself: T <= 8, device positions, a contiguous fp32 [T, n_head * head_dim] gate beside q"""
    T = q.shape[0]
    return bool(T <= 8 and xp.is_tensor(pos) and caps.on_accel(pos) and xp.is_tensor(gate) and caps.on_accel(gate) and gate.dtype == xp.float32
                and gate.is_contiguous() and tuple(gate.shape) == (T, n_head * head_dim) and gate.device == q.device)


def _tq_bias_attend(be, q, k_new, v_new, tab, sinks, pos, kw):
    """KYOJIN_TQ: global layer in the TurboQuant store (rel-bias in the fp16 ring, far keys in the pool); None = not a TQ state"""
    from kyojin_core.backends import tq_bias
    return tq_bias.attend(be, q, k_new, v_new, tab, sinks, pos, **kw,
                          prefill_fn=lambda qq, K, V, t, sk, p0, e: be.K.attention_relbias_window(qq, K, V, t, sk, p0, 0, False, 0, e))


class BiasSinkAttn(StaticWindowKv):
    """attn_gqa_bias_sink on the static store with the packed (KYOJIN_KV_BITS) and TurboQuant global layers. Data of the DeviceTable: bias_head_dims =
    the head widths served by the attention kernels (others: the reference executor `ref` where the backend has one, else the reference kernel over the
    static store); packed_gate_rows = the most rows whose gate the packed op applies itself (None = any).
    gate (not a graph param: the attn_gate span passes it) = sigmoid_gate(attention, gate) in one call."""

    def _packed_attend(self, q, k_new, v_new, tab, sinks, pos, *, gate, **kw):
        return QC.attend_relbias(self.K._kern("attn_relbias_sink_pf"), q, k_new, v_new, tab, sinks, pos, gate=gate, **kw, **self._packed_tile(q.shape[0]))

    def _packed_tile(self, T) -> dict:
        return {}

    def attn_gqa_bias_sink(self, q, k_new, v_new, tab, sinks, pos, *, n_head, n_kv, head_dim, glob, window, ext, state, gate=None):
        T, swa = q.shape[0], not glob and bool(window)
        dims = dict(n_head=n_head, n_kv=n_kv, head_dim=head_dim)
        kw = dict(dims, glob=glob, window=window, ext=ext, state=state)
        fused = caps.on_accel(q) and head_dim in self.DEVICE.bias_head_dims
        gated = lambda o: o if gate is None else self.sigmoid_gate(o, gate)
        ref = None if fused else getattr(self, "ref", None)
        if ref is not None:
            return gated(ref.attn_gqa_bias_sink(q, k_new, v_new, tab, sinks, pos, **kw))
        if glob and "kk" not in state:                                  # an empty state: TurboQuant first, then the packed store, then fp16
            o = _tq_bias_attend(self, q, k_new, v_new, tab, sinks, pos, kw)
            if o is not None:
                return gated(o)
        packed = not swa and QC.relbias_ok(state, n_kv, head_dim, q)
        if gate is not None:
            most, started = self.DEVICE.packed_gate_rows, not glob or state.get("kk") is not None
            inside = most is None or (T <= most and started) if packed else (
                fused and started and _fused_gate_ok(self.xp, q, pos, gate, n_head, head_dim))
            if not inside:
                return gated(self.attn_gqa_bias_sink(q, k_new, v_new, tab, sinks, pos, **kw))
        if packed:
            return self._packed_attend(q, k_new, v_new, tab, sinks, pos, **dims, ext=ext, state=state, gate=gate)
        if isinstance(tab, LowRankBias) and not (fused and T > 8):
            tab = tab.materialize()
        o = self._static_kv_attend(q, k_new, v_new, tab, sinks, pos, **dims, swa=swa, window=window, ext=ext, state=state, gate=gate, decode_ok=fused)
        return o.reshape(T, n_head * head_dim)

    def attn_gqa_bias_sink_batch(self, q, k_new, v_new, tab, sinks, pos, *, n_head, n_kv, head_dim, glob, window, ext, states, rows, gate=None):
        """run_batch hook: the decode / verify rows (`rows` each) of N sessions over their own fp16 stores (global layers, live window rows, rings) or the arena's address
        rows, in the launches of one session; None = the per-session loop: other rows or stores, a store to allocate or grow, a capture before its eager step"""
        T, swa = rows if isinstance(rows, int) else 0, not glob and bool(window)
        arena = isinstance(states, ArenaStates)
        if not (1 <= T <= 8 and T * (n_head // n_kv) <= 32 and n_head % n_kv == 0 and caps.on_accel(q) and head_dim in self.DEVICE.bias_head_dims
                and q.shape[0] == len(states) * T and hasattr(pos, "numel") and caps.on_accel(pos) and pos.numel() == q.shape[0]):
            return None
        if not arena and any(not fp16_store(s, ring=True) or not s.get("_ring") and int(s.get("n", 0)) + T > s["kk"].shape[1] for s in states):
            return None
        fold = gate if gate is not None and _fused_gate_ok(self.xp, q, pos, gate, n_head, head_dim) else None
        o = self._attn_sessions(q, k_new, v_new, tab.materialize() if isinstance(tab, LowRankBias) else tab, sinks, pos, states, rows=T, n_head=n_head, n_kv=n_kv,
                                head_dim=head_dim, window=int(window) if swa else 0, ext=ext, gate=fold)
        if o is None:
            return None
        if not arena and not caps.capturing():
            for s in states:
                s["n"] = int(s.get("n", 0)) + T
        o = o.reshape(q.shape[0], n_head * head_dim)
        return o if gate is fold else self.sigmoid_gate(o, gate)

    attn_gqa_bias_sink_batch.arena = True
    attn_gqa_bias_sink_batch.arena_node = lambda be, p: (
        None if p["head_dim"] in be.DEVICE.bias_head_dims and p["n_head"] // p["n_kv"] <= 32 else f"rel-bias attention with {p['head_dim']} values a head")

    def rel_bias_table(self, R, *, extent, table):
        """prefill rows (> 8) on the device: the factors (LowRankBias), built per tile by the attention kernel; decode / verify rows: the table"""
        xp = self.xp
        if (xp.is_tensor(R) and caps.on_accel(R) and R.dim() == 3 and R.shape[0] > 8 and xp.is_tensor(table) and table.dim() == 2
                and R.shape[-1] <= 32):
            rk = int(R.shape[-1])
            if tuple(table.shape) == (rk, int(extent)):
                return LowRankBias(R, table.float().contiguous())
            if tuple(table.shape) == (int(extent), rk):
                return LowRankBias(R, table.t().float().contiguous())
        return super().rel_bias_table(R, extent=extent, table=table)


class KernelBlocks:
    """dispatch of the blocks a backend serves from kernel modules it loads by name (`km(module)`): kernel where `supported()`, else the reference;
    KV cache kinds by table; weight planning; segment compile; the residual-stream dtype; the linear entry behind the merged-sibling launches.
    Backend hooks: km, xp, OPS, STREAM_FLAG, _sparse_prefill_reference, _plan_concat, _plan_aux_caches, _merge_lookup, _linear_single,
    _attn_mla_graph, _attn_mla_kernel, _moe_experts."""

    KV_KINDS: dict = {"tq": ("tq", "TQKVCache")}        # kind -> (kernel module, cache class)
    # Executor segment compile (graph/exec.py _seg_plan; the engine turns it on for graphs whose whole step cannot compile): blocks that are pure
    # array functions of their inputs and weights (no host reads, no host positions, no state).
    # hyper_connection and rope_heads, tried on an eager MLA MoE pack (M5 Ultra, same logits): 1 row 20.4 against 20.9 ms, 4 rows of one user 32.1 against
    # 32.5, 4 users within the noise: left out.
    seg_compile_blocks = frozenset((
        "add", "rmsnorm", "linear", "sigmoid_gate", "group_linear", "dense_mlp", "moe_route", "moe_experts", "moe_latent", "vha_postmix",
        "expand_streams", "mean_streams", "hyper_head", "hc_gates", "hc_collapse", "hc_residual", "hc_pre_norm", "hc_residual_pre_norm",
        "hc_pre_norm_ext", "hc_residual_pre_norm_ext"))
    STREAM_FLAG: tuple = ()     # (flag name, env name) of the backend's residual-stream dtype

    @property
    def stream(self):
        """the residual-stream dtype (embed rows, residual adds, norm outputs): STREAM_FLAG = fp16 (default) | fp32 | bf16, read once per backend.
        fp16 is V1's numerics (fp16 end to end, so a stored-format linear gets fp16 rows and casts nothing); the RMS norm accumulates in fp32 whatever
        the arm, and the logits are returned fp32 in the 16-bit arms."""
        d = self.__dict__.get("_stream")
        if d is None:
            flag, env = self.STREAM_FLAG
            d = self.__dict__["_stream"] = make_stream_dtype(
                read_flag=lambda: _flags.value(flag), resolve_attr=lambda name: getattr(self.xp, name),
                mapping=STREAM_DTYPES, default="fp16", strict=True, flag_label=env)()
        return d

    def seg_compile(self, fn):
        return self.xp.compile(fn)

    def seg_is_array(self, x) -> bool:
        return isinstance(x, self.xp.array)

    def fused_patterns(self):
        """step-compiler patterns (graph/program.py): the add + RMSNorm seam for 16-bit streams (engine/fused_seams; None from its fn = the nodes one by one)"""
        from kyojin_core.engine.fused_seams import fused_patterns
        return fused_patterns()

    def add_f32(self, a, b):
        """fp32 shadow of a residual add: both operands cast to fp32, fp32 out"""
        return a.astype(self.xp.float32) + b.astype(self.xp.float32)

    def rmsnorm_f32(self, x, *, eps, weight=None, split=None, weight_offset=0.0, head_dim=None, scale=1.0):
        """graph/router_fp32 twin: the same norm on x cast to fp32 (fp32 weight path, fp32 output) for the MoE router's input"""
        f32 = self.xp.float32
        return self.rmsnorm(x.astype(f32), eps=eps, weight=weight, split=split, weight_offset=weight_offset, head_dim=head_dim, scale=scale).astype(f32)

    def rel_bias_table(self, R, *, extent, table):
        return BM.rel_bias_table(R, extent, table)

    # ---- routes to the backend's own seams
    def attn_mla_absorbed(self, *a, **k):
        if "n_head" in k:                                   # catalog layout (graph executor), else the kernel's operand layout
            return self._attn_mla_graph(*a, **k)
        return self._attn_mla_kernel(*a, **k)

    def moe_experts(self, *a, **k):
        return self._moe_experts(*a, **k)                   # an extension may replace _moe_experts alone

    # ---- blocks that are one kernel of one module (operand order only; the maths is the kernel's)
    def _attn_mla_kernel(self, qa, q_pe, buf, off, *, kind, extra, sinks, scale, window):
        return self.km("mla_decode_vec").attend(qa, q_pe, buf, off, kind, extra, sinks, scale, window)

    def kv_tq_write(self, y, *, bits):
        return self.km("tq").tq_write(y, bits)

    def kv_tq_read(self, words, scale, *, bits, dim, dtype=None):
        return self.km("tq").tq_dequant(words, scale, bits, dim, dtype or self.xp.float16)

    def attn_tq_decode(self, q, kpool, vpool, sink, ring, *, length, scale, window, sink_n, kbits, vbits):
        """Spec: kyojin_core/kv/tq_format.py. The fused kernel of the tq module through a cache shell over the given arrays (block_math.tq_decode)."""
        return BM.tq_decode(self.km("tq"), q, kpool, vpool, sink, ring, length=length, scale=scale, window=window, sink_n=sink_n, kbits=kbits, vbits=vbits)

    def attn_sparse_dsa_decode(self, q, ring, pool, idx, sink, rt, it, pos, *, heads, rd, scale):
        return self.km("fuse_attn").attend(q, ring, pool, idx, sink, rt, it, pos, heads, rd, scale)

    def attn_sparse_dsa_rows(self, q, ring, kvp, pool, idx, sink, rt_all, it_all, pos, *, heads, rd, scale):
        fa = self.km("fuse_attn")
        return fa.attend_rows(q, fa.kv_apply(ring, kvp, pos), pool, idx, sink, rt_all, it_all, pos, heads, rd, scale)

    def linear_attn_gdn_pre(self, qkv, conv_state, conv_w, a, b, a_log, dt_bias, *, hk, hv):
        return self.km("gdn_pf").pre(qkv, conv_state, conv_w, a, b, a_log, dt_bias, hk, hv)

    def linear_attn_gdn_step(self, qkv, z, a, b, conv_state, state, conv_w, a_log, dt_bias, norm_w, *, norm_eps, hk, hv):
        return self.km("gdn_fuse").fused_step(qkv, z, a, b, conv_state, state, conv_w, a_log, dt_bias, norm_w, norm_eps, hk, hv)

    def linear_attn_kda(self, q, k, v, a, beta, a_log, dt_bias, state, *, lower_bound):
        return self.km("kda_nax").kda_nax(q, k, v, a, beta, a_log, dt_bias, lower_bound, state)

    def hc_partials(self, x, fn):
        return self.km("hc_decode").partials(x, fn)

    def hc_pre(self, x, part, hc, norm_w, *, norm_eps):
        return self.km("hc_decode").pre(x, part, hc, norm_w, norm_eps)

    def hc_expand(self, out, x, pc, fn_next):
        return self.km("hc_decode").expand(out, x, pc, fn_next)

    def linear_grouped(self, x, *, weight):
        return weight(x)                                    # the grouped weight object launches itself

    def _hc_mixes_reference(self, x, hc_fn, *, norm_eps):
        return BM.hc_mixes(self.OPS, x, hc_fn, norm_eps=norm_eps)

    def kv_cache(self, kind, **kw):
        if kind not in self.KV_KINDS:
            raise BlockUnsupported("kv_cache kind " + kind)
        mod, cls = self.KV_KINDS[kind]
        return getattr(self.km(mod), cls)(**kw)

    def attn_mla_prefill(self, qa, q_pe, rows, ids, *, scale, sinks=None):
        m = self.km("mla_flash_pf")
        fn = m.attend if m.supported(qa, q_pe, rows, ids, sinks) else m.reference
        return fn(qa, q_pe, rows, ids, scale, sinks)

    def attn_sparse_prefill(self, q, window, pool, idxs, sinks, *, scale, win):
        m = self.km("attn_prefill")
        if m.supported(q, window, pool):
            return m.sparse_attention(q, window, pool, idxs, scale, sinks, win)
        return self._sparse_prefill_reference(q, window, pool, m.key_ids(q.shape[2], window.shape[1], idxs, win), sinks, scale=scale)

    def hc_mixes(self, x, hc_fn, *, norm_eps):
        m = self.km("mhc_prefill")
        return m.mixes(x, hc_fn, norm_eps) if m.supported(x, hc_fn, 4) else self._hc_mixes_reference(x, hc_fn, norm_eps=norm_eps)

    def plan_weights(self, graph, weights):
        """executor hook (once, first run): merge same-input sibling linears, build the aux caches"""
        self._plan_concat(graph, weights)
        self._plan_aux_caches(graph, weights)
        return super().plan_weights(graph, weights) if hasattr(super(), "plan_weights") else None

    def linear(self, x, *, weight, bias=None):
        y = self._linear(x, weight)
        return y if bias is None else y + bias

    def _linear(self, x, weight):
        hit = self._merge_lookup(x, weight, self._linear_single)
        return hit if hit is not None else self._linear_single(x, weight)
