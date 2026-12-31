# SPDX-License-Identifier: MIT
"""The per-expert EXL3 linears of one routed-MoE layer, before any device work: what a stack is, whether the kernels take it (metadata only, no byte
read) and its host read into the ragged layout (words + offsets + bitrate codes) that every machine uploads."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from kyojin_core.ref.exl3_k import code_of, exl3_k_from_width, exl3_pack_check
from kyojin_core.weights.fastload import load_workers
from kyojin_core.weights.formats import is_exl3_fmt
from kyojin_core.weights.pack_descriptor import cb_of, exl3_hadamard_keys

# codebook codes of a stack as the routed-MoE kernels take them (the `mcg` int argument); 3inst = the EXL3 default, neither marker tensor
CB_MUL1, CB_MCG, CB_3INST = 0, 1, 2
CB_CODE = {"mul1": CB_MUL1, "mcg": CB_MCG, "3inst": CB_3INST}
CB_NAME = {code: name for name, code in CB_CODE.items()}
K_DEC_OK = frozenset({3, 4, 5, 6, 7, 8, 10, 12})    # 2K the grouped decode / prefill kernels take
_DTYPES = {"i16": ("i16", "int16"), "f16": ("f16", "float16")}


def is_exl3_stack(t) -> bool:
    """any per-expert EXL3 stack: bound experts (`.get(e).op.parts`) or raw indexable ones (`[e]` -> an EXL3 tensor). A stack whose `[e]` is a
    dense tensor it builds (DENSE_ITEMS) is none, and is not asked: reading one expert of every layer is a second of host time"""
    if t is None or not getattr(t, "n_experts", 0) or getattr(t, "DENSE_ITEMS", False):
        return False
    try:
        if is_exl3_fmt(getattr(t, "fmt", None)) and hasattr(t, "get"):
            return isinstance(getattr(getattr(t.get(0), "op", None), "parts", None), dict)
        return hasattr(t, "__getitem__") and is_exl3_fmt(getattr(t[0], "fmt", None))
    except Exception:
        return False


def cb_marker(cb: str, value=None) -> dict:
    """the codebook marker entry of a parts dict (what pack_descriptor.cb_of reads back); 3inst has neither"""
    return {} if cb == "3inst" else {cb: value}


def parts_ok(p, *, contiguous: bool) -> bool:
    """p holds trellis [kt, nt, w] int16 + fp16 suh / svh (`contiguous`: device tensors, each must also be contiguous)"""
    if not isinstance(p, dict) or not {"trellis", "suh", "svh"} <= p.keys():
        return False
    for key, want in (("trellis", "i16"), ("suh", "f16"), ("svh", "f16")):
        t = p[key]
        kind = str(getattr(t, "fmt", None) or getattr(t, "dtype", "")).rsplit(".", 1)[-1]
        if kind not in _DTYPES[want] or (contiguous and not t.is_contiguous()) or (key == "trellis" and len(t.shape) != 3):
            return False
    return True


def _checked_parts(mat, e: int, who: str) -> dict:
    """the trellis / suh / svh of expert e with their dtypes checked; a bound (device) expert must also be contiguous"""
    bound = hasattr(mat, "get")
    obj = mat.get(e) if bound else mat[e]
    p = getattr(getattr(obj, "op", None), "parts", None) if bound else getattr(obj, "parts", None)
    if not parts_ok(p, contiguous=bound):
        raise ValueError(f"ExpertStack: missing or invalid trellis / suh / svh tensor on {who}")
    return p


class StackShape(tuple):
    """(n, H, I_max, codebook code, 2K gate, 2K down, K groups, decode-eligible); .i_of int32[n] = I_e of every expert, .i_max, .uniform_i, .gated"""

    def __new__(cls, fields, i_of: np.ndarray, gated: bool):
        self = super().__new__(cls, fields)
        self.i_of, self.i_max, self.uniform_i, self.gated = i_of, int(i_of.max()), bool((i_of == i_of[0]).all()), gated
        return self


def precheck_stack(gate, up, down, purpose: str = "any"):
    """shapes, exact half-bit K and one codebook, from metadata BEFORE any device byte moves
    -> StackShape. gate None = a 2-matrix (non-gated) stack: its 2K gate list repeats the up one. H is uniform, the intermediate width I_e may differ
    between experts (>= 128, multiple of 128; I = the widest). ValueError = not a stack the kernels take"""
    gated = gate is not None
    n = int(up.n_experts)
    if n <= 0 or int(down.n_experts) != n or (gated and int(gate.n_experts) != n):
        raise ValueError(f"ExpertStack: mismatched expert counts ({gate.n_experts if gated else None}, {up.n_experts}, {down.n_experts})")
    H = 0
    i_of = np.zeros(n, np.int32)
    cbs, widths = set(), {}
    for name, mat in (("g", gate), ("u", up), ("d", down)):
        if mat is None:
            continue
        widths[name] = []
        for e in range(n):
            p = _checked_parts(mat, e, f"{name}[{e}]")
            sh = tuple(p["trellis"].shape)
            if not exl3_pack_check(sh[2], ranged=False):
                raise ValueError(f"ExpertStack: non-half-bit trellis width {sh[2]} on {name}[{e}]")
            h, i = (int(sh[1]) * 16, int(sh[0]) * 16) if name == "d" else (int(sh[0]) * 16, int(sh[1]) * 16)
            H = H or h
            i_of[e] = i_of[e] or i
            if h != H or i != i_of[e]:
                raise ValueError(f"ExpertStack: non-uniform {name} shape {(h, i)} on expert {e} (H, I_e = {(H, int(i_of[e]))})")
            widths[name].append(sh[2] // 8)
            cbs.add(cb_of(p) if not {"mcg", "mul1"} <= p.keys() else "both")
    if len(cbs) != 1 or "both" in cbs:
        raise ValueError(f"ExpertStack: unsupported or mixed codebook {cbs!r} (needs one uniform codebook: mcg, mul1 or 3inst)")
    if gated and widths["g"] != widths["u"]:
        raise ValueError("ExpertStack: gate and up of an expert must share K")
    pairs = list(zip(widths["u"], widths["d"]))
    groups = sorted({(a / 2.0, c / 2.0) for a, c in pairs})
    k_ok = bool((i_of % 128 == 0).all() and (i_of >= 128).all()) and all(a in K_DEC_OK and c in K_DEC_OK for a, c in pairs)
    dec_ok, pf_ok = k_ok and H % 512 == 0, k_ok and H % 128 == 0      # codebook / K groups at prefill: moe_prefill.supported
    cbk = CB_CODE[next(iter(cbs))]
    I = int(i_of.max())
    if purpose == "dec" and not dec_ok:
        raise ValueError(f"ExpertStack: not eligible for exl3_dec_moe (H={H}, I={I}, groups={groups})")
    if purpose == "prefill" and not pf_ok:
        raise ValueError(f"ExpertStack: not eligible for moe_prefill (H={H}, I={I}, mcg={cbk == CB_MCG}, groups={groups})")
    return StackShape((n, H, I, cbk, widths["u"], widths["d"], groups, dec_ok), i_of, gated)


def _copy_views(ts: list, out: np.ndarray, dst: list) -> None:
    """default bulk reader: each tensor's bytes at its offset of `out`, on the load threads"""
    flat = out.reshape(-1).view(np.uint8)

    def one(i):
        raw = np.ascontiguousarray(ts[i].view()).reshape(-1).view(np.uint8)
        flat[dst[i]:dst[i] + raw.size] = raw

    with ThreadPoolExecutor(max_workers=load_workers() if len(ts) > 4 else 1) as ex:
        list(ex.map(one, range(len(ts))))


def _stacked(ts: list, gather) -> np.ndarray:
    """small tensors (the per-expert suh / svh vectors) -> one array [n, *shape]; vectors of different lengths (variable I_e) are zero-padded to
    the longest: a few MB a layer, and a fixed row stride for every kernel (the zeros also keep the dead columns of a narrow expert at 0)"""
    shapes = [tuple(t.shape) for t in ts]
    widest = max(shapes)
    out = (np.empty if len(set(shapes)) == 1 else np.zeros)((len(ts), *widest), np.float16)
    step = out[0].nbytes
    gather(ts, out, [i * step for i in range(len(ts))])
    return out


def read_ragged(ts: list, gather=None) -> dict:
    """HOST side of one EXL3 expert stack (the per-expert linears `ts`, K may differ between experts): every trellis in one uint32 buffer (`off` in
    words, n + 1), the bitrate codes `ks` and the stacked suh / svh. `kt` / `nt` are the widest tile counts; when they differ between experts
    (variable I_e) `kt_of` / `nt_of` (int32 [n]) hold each expert's. `gather(tensors, out, byte offsets)` = the bulk reader of the caller."""
    gather = gather or _copy_views
    trs = [t.parts["trellis"] for t in ts]
    off = np.concatenate([[0], np.cumsum([int(np.prod(x.shape)) // 2 for x in trs])]).astype(np.uint32)
    assert sum(int(np.prod(x.shape)) // 2 for x in trs) < 2 ** 32, "EXL3 stack over 2^32 words"
    buf = np.empty(int(off[-1]), np.uint32)
    gather(trs, buf, [4 * int(o) for o in off[:-1]])
    su_k, sv_k = exl3_hadamard_keys(ts[0].parts)
    kts, nts = (np.array([int(x.shape[d]) for x in trs], np.int32) for d in (0, 1))
    ragged = {k: v for k, v in (("kt_of", kts), ("nt_of", nts)) if (v != v[0]).any()}
    return dict(**ragged, cb=(getattr(ts[0], "meta", None) or {}).get("codebook") or cb_of(ts[0].parts), buf=buf, off=off,
                ks=np.array([code_of(exl3_k_from_width(x.shape[2], getattr(t, "name", "?"))) for t, x in zip(ts, trs)], np.uint8),
                kt=int(kts.max()), nt=int(nts.max()),
                suh=_stacked([t.parts[su_k] for t in ts], gather), svh=_stacked([t.parts[sv_k] for t in ts], gather))
