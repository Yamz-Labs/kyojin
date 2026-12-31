# SPDX-License-Identifier: MIT
"""Fused Metal kernel for `depth_mix` (decode rows T <= 8): unweighted RMS norm of `n` state rows +
dot with `nq` queries / sqrt(H) + softmax + weighted sum in ONE Metal launch (fp32 math, any float dtype inputs)."""
from __future__ import annotations

import functools

import mlx.core as mx

from . import kernels as KN

NT = 256
NSG = NT // 32
_DT = {mx.float32: "f", mx.float16: "h", mx.bfloat16: "b"}


_OUT_CTYPE = {mx.float32: "float", mx.float16: "half", mx.bfloat16: "bfloat16_t"}


def depth_source(n: int, nq: int, H: int, eps: float, norm_eps: float | None = None, out_t: str = "float", shared_nw: bool = False) -> str:
    V = n * (1 + nq)
    TG_SZ = max(NSG * V, NSG * nq)
    L = []
    a = L.append
    a("const uint t = threadgroup_position_in_grid.x; const uint lid = thread_position_in_threadgroup.x;")
    a("const uint sg = simdgroup_index_in_threadgroup; const uint ln = thread_index_in_simdgroup;")
    a(f"threadgroup float tg[{TG_SZ}];")
    a(f"float acc[{V}];")
    a(f"for (int v = 0; v < {V}; ++v) acc[v] = 0.0f;")
    a(f"for (uint h = lid; h < {H}; h += {NT}) {{")
    for j in range(nq):
        a(f"  const float q{j} = float(qq[{j * H} + h]);")
    for i in range(n):
        a(f"  const float x{i} = float(b{i}[t * {H} + h]);")
        a(f"  acc[{i}] += x{i} * x{i};")
        for j in range(nq):
            a(f"  acc[{n + i * nq + j}] += x{i} * q{j};")
    a("}")
    a(f"for (int v = 0; v < {V}; ++v) {{ const float s = simd_sum(acc[v]); if (ln == 0) tg[sg * {V} + v] = s; }}")
    a("threadgroup_barrier(mem_flags::mem_threadgroup);")
    a(f"float tot[{V}];")
    a(f"for (int v = 0; v < {V}; ++v) {{ float s = 0.0f; for (int g = 0; g < {NSG}; ++g) s += tg[g * {V} + v]; tot[v] = s; }}")
    a(f"float r[{n}];")
    a(f"for (int i = 0; i < {n}; ++i) r[i] = 1.0f / metal::precise::sqrt(tot[i] * {1.0 / H!r}f + {eps!r}f);")
    a(f"float c[{n * nq}];")
    a(f"for (int j = 0; j < {nq}; ++j) {{")
    a(f"  float sc[{n}]; float m = -INFINITY;")
    a(f"  for (int i = 0; i < {n}; ++i) {{ sc[i] = r[i] * tot[{n} + i * {nq} + j] * {float(H) ** -0.5!r}f; m = metal::max(m, sc[i]); }}")
    a("  float z = 0.0f;")
    a(f"  for (int i = 0; i < {n}; ++i) {{ sc[i] = metal::precise::exp(sc[i] - m); z += sc[i]; }}")
    a(f"  for (int i = 0; i < {n}; ++i) c[i * {nq} + j] = sc[i] / z * r[i];")
    a("}")
    if norm_eps is None:
        a(f"for (uint h = lid; h < {H}; h += {NT}) {{")
        for i in range(n):
            a(f"  const float y{i} = float(b{i}[t * {H} + h]);")
        for j in range(nq):
            a(f"  y[(t * {nq} + {j}) * {H} + h] = " + " + ".join(f"c[{i * nq + j}] * y{i}" for i in range(n)) + ";")
        a("}")
    else:
        R = (H + NT - 1) // NT
        a(f"float ov[{nq * R}]; float sq[{nq}];")
        a(f"for (int j = 0; j < {nq}; ++j) sq[j] = 0.0f;")
        a(f"for (uint rr = 0; rr < {R}; ++rr) {{")
        a(f"  const uint h = lid + rr * {NT};")
        a(f"  if (h < {H}) {{")
        for i in range(n):
            a(f"    const float y{i} = float(b{i}[t * {H} + h]);")
        for j in range(nq):
            expr = " + ".join(f"c[{i * nq + j}] * y{i}" for i in range(n))
            a(f"    const float v{j} = {expr}; ov[{j * R} + rr] = v{j}; sq[{j}] += v{j} * v{j};")
        a("  }")
        a("}")
        a("threadgroup_barrier(mem_flags::mem_threadgroup);")
        a(f"for (int j = 0; j < {nq}; ++j) {{ const float s = simd_sum(sq[j]); if (ln == 0) tg[sg * {nq} + j] = s; }}")
        a("threadgroup_barrier(mem_flags::mem_threadgroup);")
        a(f"float inv[{nq}];")
        a(f"for (int j = 0; j < {nq}; ++j) {{ float s = 0.0f; for (int g = 0; g < {NSG}; ++g) s += tg[g * {nq} + j]; inv[j] = 1.0f / metal::precise::sqrt(s * {1.0 / H!r}f + {float(norm_eps)!r}f); }}")
        a(f"for (uint rr = 0; rr < {R}; ++rr) {{")
        a(f"  const uint h = lid + rr * {NT};")
        a(f"  if (h < {H}) {{")
        for j in range(nq):
            nw_idx = "h" if shared_nw else f"{j * H} + h"
            a(f"    y[(t * {nq} + {j}) * {H} + h] = static_cast<{out_t}>(ov[{j * R} + rr] * inv[{j}] * float(nw[{nw_idx}]));")
        a("  }")
        a("}")
    return "\n".join(L)


@functools.lru_cache(maxsize=None)
def _kern(n: int, nq: int, H: int, eps: float, dts: str, norm_eps: float | None = None, out_t: str = "float", shared_nw: bool = False):
    names = [f"b{i}" for i in range(n)] + ["qq"] + (["nw"] if norm_eps is not None else [])
    etag = f"{eps:.6g}".replace("-", "m").replace("+", "p").replace(".", "d")
    ntag = "" if norm_eps is None else ("_n" + ("s" if shared_nw else "p") + f"{norm_eps:.6g}".replace("-", "m").replace("+", "p").replace(".", "d") + f"_{out_t}")
    return KN._kern(
        ("depth_mix", n, nq, H, eps, dts, norm_eps, out_t, shared_nw),
        name=f"kyojin_depth_mix_n{n}q{nq}h{H}_e{etag}_{dts}{ntag}",
        input_names=names,
        output_names=["y"],
        source=depth_source(n, nq, H, eps, norm_eps=norm_eps, out_t=out_t, shared_nw=shared_nw),
        header="",
    )


def depth_mix_rows(rows, queries, H: int, eps: float = 1e-6, *, norm_w=None, norm_eps: float | None = None, out_dtype=None):
    """Fused depth_mix over `n` [T, H] arrays -> [T, nq, H] (fp32, or out_dtype when fused with rmsnorm)."""
    n = len(rows)
    T = rows[0].shape[0]
    nq = queries.shape[0]
    ins = list(rows) + [queries]
    dts = "".join(_DT[a.dtype] for a in ins)
    odt, norm = mx.float32, {}
    if norm_w is not None and norm_eps is not None:                     # fused with the output rmsnorm: one shared [H] weight or one per query
        norm = dict(norm_eps=float(norm_eps), shared_nw=norm_w.ndim == 1 and norm_w.shape[0] == H)
        ins.append(norm_w)
        dts += _DT[norm_w.dtype]
        odt = out_dtype or mx.float32
        norm["out_t"] = _OUT_CTYPE[odt]
    return _kern(n, nq, H, float(eps), dts, **norm)(inputs=ins, grid=(NT * T, 1, 1), threadgroup=(NT, 1, 1), output_shapes=[(T, nq, H)], output_dtypes=[odt])[0]
