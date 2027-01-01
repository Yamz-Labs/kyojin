"""Multimodal rotary positions (Qwen2-VL / Qwen3-VL / Qwen3.5 mrope), the TRUNK half: rope_heads nodes consume the graph input
`rope_pos` (the plumbing half, vision/mrope.py, feeds it: int64 [3, n] t / h / w; text rows = text_rows(pos, delta), a stride-0 expand).
  - `pos` stays the 1-D sequence index (KV slot, causal mask); only rope_heads nodes read `rope_pos` (node_ins), any other node keeps `pos`.
  - an attention that ropes its keys itself (KEY_ROPED) does it at `pos` in its kernels: node_ins turns the key rows by rope_pos - pos first,
    so they land at rope_pos. A graph holding one is fed NO rope_pos while the delta is 0 (ropes_keys): its text path is the plain one.
  - a run without `rope_pos` (a path not wired yet, a graph without mrope) ropes at `pos`, exactly as before.
  - only graphs whose config declares an mrope_section are converted here; a graph whose rope nodes read "rope_pos" directly gets
    the raw [3, n] (its rope block owns the sections). MLX rows are left alone (the MLX trunk rope).
  - [3, n] with a stride-0 axis 0 (text_rows) -> row 0: the 1-D rope on its fast path, no host sync, capture-safe. Text-only requests
    (delta 0) are therefore BITWISE today's rope.
  - a materialized [3, n] (a prefill chunk with image rows): equal axes -> row 0 (checked outside a CUDA capture), else per-frequency
    positions [n, sum(mrope_section)] (frequency j rotates by the axis mrope_section assigns to it), consumed by rope_heads.
  - lazy (tracing) rows take the same route. A compiled step cannot look at its rows: they are text rows (row 0), except the eager prompt rows of
    an image request, marked on the backend (_mrope_prompt: stepper prompt read, vision/graph_hook)."""
from __future__ import annotations

import numpy as np

from kyojin_core import arrays
from kyojin_core.backends.registry import FRAMEWORKS     # rows of these take `rope_pos` in place of `pos`

from .ops import get_ops, traces
from .sparse_mla import rope_positions


def section(config: dict):
    """(mrope_section, interleaved) of a text config (rope_parameters / rope_scaling, also under text_config), or None. Both forms of the
    dict: flat, or one per layer type ({type: {mrope_section, ...}}); the graph feeds every layer one rope_pos, so the types must agree."""
    if not isinstance(config, dict):
        return None
    for c in (config, config.get("text_config") or {}):
        for k in ("rope_parameters", "rope_scaling"):
            rp = c.get(k)
            if not isinstance(rp, dict):
                continue
            parts = [rp] if "mrope_section" in rp else [v for v in rp.values() if isinstance(v, dict)]
            got = {(tuple(int(s) for s in p.get("mrope_section") or ()), bool(p.get("mrope_interleaved", False))) for p in parts}
            if not any(sec for sec, _ in got):
                continue
            if len(got) > 1:
                raise ValueError(f"mrope: the layer types of {k} disagree: {sorted(got)}")
            return got.pop()
    return None


def freq_axes(sec, interleaved: bool, n_freq: int) -> list:
    """the position axis (0 = t, 1 = h, 2 = w) of each rotary frequency j < n_freq.
    interleaved (HF apply_interleaved_mrope, Qwen3-VL / Qwen3.5): j % 3 == 1 and j < 3 * sec[1] -> h, j % 3 == 2 and j < 3 * sec[2] -> w,
    else t. chunked (Qwen2-VL): the first sec[0] frequencies t, the next sec[1] h, the rest w."""
    if interleaved:
        ax = [0] * n_freq
        for axis, off in ((1, 1), (2, 2)):
            for j in range(off, min(3 * sec[axis], n_freq), 3):
                ax[j] = axis
        return ax
    out = []
    for axis, n in enumerate(sec):
        out += [axis] * n
    return (out + [len(sec) - 1] * n_freq)[:n_freq]


ROPE_INPUT = "rope_pos"


def rope_pos(rpos, config: dict, device=None):
    """the run input `rope_pos` in the form rope_heads consumes: None / 1-D unchanged; [3, n] -> 1-D when the three axes agree
    (stride-0 expand: without looking), else [n, sum(mrope_section)] per-frequency positions"""
    if rpos is None:
        return None
    o = get_ops("torch")                                          # MLX rows are roped by the MLX trunk (prepare)
    if not o.is_tensor(rpos):
        rpos = o.put(rpos, device)
    if rpos.ndim != 2 or rpos.shape[0] != 3:
        return rpos                                              # 1-D, or already per-frequency [n, F]
    return head_rows(o, rpos, section(config))


def head_rows(o, rpos, sec_info, n_freq=None, text=False):
    """[3, n] -> the positions a rope reads: row 0 when the axes agree (`text`: known without looking), else [n, n_freq], frequency j at its own axis"""
    if text or o.rows_repeated(rpos):
        return rpos[0]                                           # text_rows: one row seen 3 times
    if not o.capturing(rpos) and o.same(rpos[0], rpos[1]) and o.same(rpos[0], rpos[2]):
        return o.contiguous(rpos[0])
    if sec_info is None:
        raise ValueError("3-axis rope positions for a text config without mrope_section")
    sec, inter = sec_info
    ax = o.as_long(freq_axes(sec, inter, n_freq or sum(sec)), o.device_of(rpos))
    return o.contiguous(o.permute(o.gather(rpos, ax, 0), 1, 0))


def prepare(vals: dict, config: dict, be=None) -> None:
    """in place, once per run: vals['rope_pos'] in the form rope_heads consumes. Only for a graph whose config declares an mrope_section
    (the hf_hybrid builders): any other graph's rope block reads the raw [3, n] itself. be: the run's backend; lazy rows are looked at only
    while it reads the prompt rows of an image request (be._mrope_prompt), else they are text rows (a traced step must not sync)."""
    rp = vals.get(ROPE_INPUT)
    sec = None if rp is None else section(config)
    if sec is None:
        return
    fw = _framework(rp)
    if fw in FRAMEWORKS and traces(fw):
        if rp.ndim == 2 and rp.shape[0] == 3:
            vals[ROPE_INPUT] = head_rows(get_ops(fw), rp, sec, text=not getattr(be, "_mrope_prompt", False))
    elif fw in FRAMEWORKS or fw == "numpy":
        p = vals.get("pos")
        vals[ROPE_INPUT] = rope_pos(rp, config, device=getattr(p, "device", None))


def _framework(x) -> str:
    return type(x).__module__.split(".")[0]


KEY_ROPED = ("attn_mla",)     # attentions whose kernels rope their own key rows, at the KV index: inputs (q, kv, pos, ...)


def key_ins(n, ins, rpos) -> list:
    """the arguments of a KEY_ROPED node with its key rows ([T, kv_lora + rope_dim], rope tail) turned by rpos - pos: the block's own
    rope at pos then lands them at rpos ([T] text rows, or [T, F] per-frequency positions of image rows)"""
    ins, dims = list(ins), int(n.params.get("rope_dim") or 0)
    if dims:
        o, pos = get_ops(_framework(rpos)), ins[2]
        if not o.is_tensor(pos):
            pos = o.put(pos, o.device_of(rpos))
        off = rpos - (pos if rpos.ndim == 1 else pos[:, None])
        kv, lat = ins[1], n.params.get("kv_lora")
        if lat is not None:
            kv = kv[:, :int(lat) + dims]                             # the rope turns the last columns: a stored projection may be wider (EXL3 pads to 128)
        ins[1] = rope_positions(o, kv[:, None], off, dims=dims, mode="norm", base=float(n.params.get("rope_base", 1e4)))[:, 0]
    return ins


def node_ins(n, vals: dict) -> list:
    """the argument values of node n when the run has a `rope_pos`: rope_heads nodes read it in place of `pos`, KEY_ROPED nodes get their
    key rows turned to it"""
    rp = vals.get(ROPE_INPUT)
    if rp is None or "pos" not in n.ins or _framework(rp) not in FRAMEWORKS:
        return [vals[v] for v in n.ins]
    if n.block == "rope_heads":
        return [rp if v == "pos" else vals[v] for v in n.ins]
    ins = [vals[v] for v in n.ins]
    return key_ins(n, ins, rp) if n.block in KEY_ROPED else ins


def wants(graph) -> bool:
    """the graph declares the rope_pos input (vision/mrope.wants_rope)"""
    return ROPE_INPUT in tuple(getattr(graph, "inputs", ()) or ())


def ropes_keys(graph) -> bool:
    """an mrope graph with a KEY_ROPED attention: a run of delta 0 without image rows must be fed no rope_pos at all (else its keys are
    turned by zero, a launch per layer)"""
    return wants(graph) and any(n.block in KEY_ROPED for n in getattr(graph, "nodes", ()) or ())


def fill_from_delta(vals: dict, graph, deltas, rows=None) -> None:
    """the executor's own rope_delta (set by the plumbing from cache.rope_delta) when the caller fed no rope_pos: rope_pos =
    text_rows(pos, delta). deltas: one int, or one per session with rows = their row counts (run_batch). All 0 = nothing fed: the
    1-D rope at pos, bitwise unchanged. Eager runs only: a captured graph feeds its own persistent buffer (cuda/graph_decode.RopeDelta)."""
    if vals.get(ROPE_INPUT) is not None or not wants(graph):
        return
    p = vals.get("pos")
    fw = None if p is None else _framework(p)
    if fw not in FRAMEWORKS or p.ndim != 1:
        return
    direct = _reads_rope_pos(graph)                                  # rope nodes wired to rope_pos itself (no pos fallback): always fed
    if isinstance(deltas, (list, tuple)):
        if not any(deltas) and not direct:
            return
        o = get_ops(fw)
        d = o.as_long(np.repeat([int(x) for x in deltas], rows), o.device_of(p))
    else:
        if not deltas and not direct:
            return
        d = int(deltas or 0)
    vals[ROPE_INPUT] = arrays.of(p).expand3(p + d)


def _reads_rope_pos(graph) -> bool:
    v = getattr(graph, "_kyo_reads_rope_pos", None)
    if v is None:
        v = any(ROPE_INPUT in tuple(getattr(n, "ins", ()) or ()) for n in getattr(graph, "nodes", ()) or ())
        try:
            graph._kyo_reads_rope_pos = v
        except Exception:                                            # noqa: BLE001  (a frozen graph object: recompute)
            pass
    return v
