"""Weight-cache census: bytes held by a backend's caches, by tensor name and dtype, and the names held more than once (shadow copies).

    from tools.mem_census import census, report
    print(report(backend))            # works on any torch backend with the _w / _t / _lin dict caches (cuda, cuda-glm-qwen, rocm)

On a GPU box compare the total with torch.cuda.memory_allocated() after load: the gap is KV, graph pools and activations, not weights."""
from __future__ import annotations

from collections import defaultdict

CACHES = ("_w", "_t", "_lin")


def _nbytes(v) -> int:
    try:
        import torch
        if torch.is_tensor(v):
            return v.numel() * v.element_size()
    except ImportError:
        pass
    inner = getattr(v, "inner", None)                                    # Exl3Linear: trellis + suh + svh (+ bias)
    if inner is not None:
        return sum(_nbytes(getattr(inner, a, None)) for a in ("trellis", "suh", "svh", "bias", "mcg", "mul1") if getattr(inner, a, None) is not None)
    if isinstance(v, (tuple, list)):
        return sum(_nbytes(x) for x in v)
    return 0


def _regions(v) -> list:
    """[(region, shape, dtype, device)] of the torch tensors in a cache value, region = (storage data_ptr, byte offset, nbytes): census_model
    tells an alias (same region) from a copy (tools/census_model.copy_kind)"""
    try:
        import torch
    except ImportError:
        return []
    out = []
    inner = None if torch.is_tensor(v) else getattr(v, "inner", None)       # torch.Tensor has an .inner METHOD: tensors first
    vals = [getattr(inner, a, None) for a in ("trellis", "suh", "svh", "bias", "mcg", "mul1")] if inner is not None else (list(v) if isinstance(v, (tuple, list)) else [v])
    for t in vals:
        if torch.is_tensor(t) and t.numel():
            out.append(((t.untyped_storage().data_ptr(), int(t.storage_offset()) * t.element_size(), t.numel() * t.element_size()),
                        tuple(t.shape), str(t.dtype).replace("torch.", ""), str(t.device)))
    return out


def census(be) -> dict:
    rows, by_name = [], defaultdict(list)
    for cname in CACHES:
        cache = (vars(be) if hasattr(be, "__dict__") else {}).get(cname, getattr(be, cname, None))
        if not isinstance(cache, dict):                      # TorchRef._t is a METHOD (torch_ref.py), not a cache: skip it
            continue
        for k, v in cache.items():
            derived = isinstance(k, tuple) and len(k) > 1 and isinstance(k[0], str) and "." not in k[0]     # ('ba', name), ('nb', name, eps)
            name = str(k[1]) if derived else (k[0] if isinstance(k, tuple) else str(k))
            tag = k[0] if derived else (str(k[1]) if isinstance(k, tuple) and len(k) > 1 else getattr(v, "dtype", ""))
            n = _nbytes(v)
            if n:
                rows.append((cname, name, str(tag), n))
                if not derived:                                  # a derived tensor ([b; a], the zero-centred norm + 1) is not a copy of its weight
                    by_name[name].append((cname, str(tag), n, _regions(v)))
    dups = {n: e for n, e in by_name.items() if len(e) > 1}
    return {"rows": rows, "total": sum(r[3] for r in rows), "dups": dups, "dup_bytes": sum(x[2] for e in dups.values() for x in sorted(e, key=lambda y: -y[2])[1:])}


def report(be, top: int = 12) -> str:
    c = census(be)
    out = [f"cached weights: {c['total'] / 2**20:.1f} MiB in {len(c['rows'])} tensors; duplicate-name bytes (everything but the largest copy): {c['dup_bytes'] / 2**20:.1f} MiB"]
    for cn, name, tag, n in sorted(c["rows"], key=lambda r: -r[3])[:top]:
        out.append(f"  {n / 2**20:10.1f} MiB  {cn:5s} {tag:10s} {name}")
    for name, e in c["dups"].items():
        out.append(f"  DUP {name}: " + ", ".join(f"{x[0]}/{x[1]}={x[2] / 2**20:.1f}MiB" for x in e))
    return "\n".join(out)


def main(argv=None) -> int:
    """per-model census, one JSON line: python tools/mem_census.py --pack DIR [--device cuda|cpu] [--runtime torch|mlx] [--ctx N]
    [--probe-tokens N] [--top N] [--out FILE] [--import MODULE]. Fields and flags: tools/census_model.py, docs/MEMORY_AUDIT.md"""
    import os
    import sys
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.dirname(here), here):
        if p not in sys.path:
            sys.path.append(p)
    import census_model
    return census_model.main(argv, be_census=census)


if __name__ == "__main__":
    raise SystemExit(main())
