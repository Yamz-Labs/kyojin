"""Tiny MLA layer for CPU tests of kyojin_core.backends.attn_kernels.attn_mla: shapes that pass its gates (heads % 16, kv_lora % 128), torch
stand-ins for the triton_attn_rows kernels it calls (same maths, fp32 accumulation, output in the query dtype), call sequences that walk the
non-CUDA paths (MHA prefill, rows prefill, einsum prefill, verify rows, decode, window, dense allow), and the resident-byte census of the
layer's absorb weights through tools/census_model.Walk (the engine of tools/mem_census.py).

    be = backend(); outs = run(be, seq, weights(...), sinks)    # with fake_triton() patched in as attn_kernels.triton_attn
    absorb_census(be, sources) -> {"bytes", "storages", "entries"}   # derived storages only (the source weights are excluded)
"""
from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import torch

H, R, NOPE, P, VD = 16, 128, 32, 16, 32

# (name, chunk lengths, env, window, allow) per call sequence; T >= 64 = attn_kernels._MLA_ROWS_MIN (MHA / rows prefill), 2..16 = verify rows
SEQS = {
    "mha_einsum_rows_decode": ([64, 32, 4, 1, 1], {}, 0, False),
    "window": ([32, 4, 1, 1], {}, 24, False),
    "allow_dense": ([32, 1], {}, 0, True),
}


def weights(combined: bool, seed: int = 0, dtype=torch.float32):
    """split: {"k_b": [H, R, NOPE], "v_b": [H, VD, R]}; combined: {"kv_b": [H * (NOPE + VD), R]} (HF layout) with the same values"""
    g = torch.Generator().manual_seed(seed)
    k_b = (torch.randn(H, R, NOPE, generator=g) * 0.2).to(dtype)
    v_b = (torch.randn(H, VD, R, generator=g) * 0.2).to(dtype)
    if not combined:
        return {"k_b": k_b, "v_b": v_b}
    return {"kv_b": torch.cat([k_b.transpose(1, 2), v_b], 1).reshape(H * (NOPE + VD), R).clone()}   # clone: not a view (a view's _base pins the source)


def split_of(w):
    """the split k_b / v_b of either layout (the TorchRef reference takes split weights)"""
    if "k_b" in w:
        return w["k_b"], w["v_b"]
    kv = w["kv_b"].reshape(H, NOPE + VD, R)
    return kv[:, :NOPE].transpose(1, 2).contiguous(), kv[:, NOPE:].contiguous()


def chunks(lens, seed: int = 1, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    out, n = [], 0
    for T in lens:
        q = torch.randn(T, H * (NOPE + P), generator=g).to(dtype)
        kva = torch.randn(T, R + P, generator=g).to(dtype)
        out.append((q, kva, torch.arange(n, n + T)))
        n += T
    return out


def allow_mask(T, N, seed=7):
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(T, N, generator=g) < 0.6
    m[:, 0] = True
    return m


def _attend(qq, K, lo, hi, sinks, scale, da):
    """[T, H, da + dr] latent queries over K [N, da + dr], keys [lo_t, hi_t) per row, optional sink -> [T, H, da] in qq.dtype"""
    q, k = qq.float(), K.float()
    sc = torch.einsum("thd,nd->htn", q, k) * scale
    j = torch.arange(K.shape[0])
    vis = (j[None, :] >= lo.long()[:, None]) & (j[None, :] < hi.long()[:, None])
    sc = sc.masked_fill(~vis[None], float("-inf"))
    if sinks is not None:
        sc = torch.cat([sc, sinks.float()[:, None, None].expand(-1, qq.shape[0], 1)], -1)
    p = torch.softmax(sc, -1)
    if sinks is not None:
        p = p[..., :-1]
    return torch.einsum("htn,nd->thd", p, k[:, :da]).to(qq.dtype)


def fake_triton(calls: list | None = None):
    """torch stand-ins for the triton_attn_rows entry points attn_mla uses; `calls` records (name, extra) per call"""
    rec = (lambda *x: calls.append(x)) if calls is not None else (lambda *x: None)

    def attn_rows(qq, sets, scale, sink=None, da=None, **_):
        (K, lo, hi, _mx), = sets
        rec("attn_rows", qq.shape[0])
        return _attend(qq, K, lo, hi, sink, scale, da)

    def mla_rows_attention(qq, K, sinks, scale, n0, *, da, **_):
        T = qq.shape[0]
        rec("mla_rows_attention", T)
        return _attend(qq, K, torch.zeros(T), n0 + 1 + torch.arange(T), sinks, scale, da)

    def mla_rows_split_attention(qq, K, sinks, scale, n0, *, da, **_):
        rec("mla_rows_split_attention", qq.shape[0])
        return mla_rows_attention(qq, K, sinks, scale, n0, da=da)

    def mla_mha_rows(q, kn, kp, v, scale, n0, b0, **_):
        """one key block of the non-absorbed prefill: output normalized over the block + its base-2 log-sum-exp"""
        rec("mla_mha_rows", q.shape[0])
        T, nope = q.shape[0], kn.shape[2]
        sc = (torch.einsum("thd,nhd->thn", q[..., :nope].float(), kn.float()) + torch.einsum("thd,nd->thn", q[..., nope:].float(), kp.float())) * scale
        vis = b0 + torch.arange(kn.shape[0])[None, :] <= n0 + torch.arange(T)[:, None]
        sc = sc.masked_fill(~vis[:, None], float("-inf"))
        return torch.einsum("thn,nhd->thd", torch.softmax(sc, -1).nan_to_num(0.0), v.float()), torch.logsumexp(sc, -1) / math.log(2.0)

    return SimpleNamespace(attn_rows=attn_rows, mla_rows_attention=mla_rows_attention, mla_rows_split_attention=mla_rows_split_attention,
                           mla_mha_rows=mla_mha_rows, mla_mha_ok=lambda hd, rope_dim, vd, da: True)


def backend():
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef

    class Fast(AttnKernels, TorchRef):
        pass
    return Fast()


def reference():
    from kyojin_core.backends.torch_ref import TorchRef
    return TorchRef()


def run(be, seq: str, w: dict, sinks=None, dtype=torch.float32, ref: bool = False):
    """outputs of one call sequence (fresh state); ref=True runs the TorchRef reference on split fp32 weights instead"""
    lens, env, window, allow_on = SEQS[seq]
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        st, outs = {}, []
        kw = dict(zip(("k_b", "v_b"), (t.float() for t in split_of(w)))) if ref else w
        for i, (q, kva, pos) in enumerate(chunks(lens, dtype=torch.float32 if ref else dtype)):
            allow = allow_mask(q.shape[0], int(pos[-1]) + 1) if allow_on and i == 0 else None
            outs.append(be.attn_mla(q, kva, pos, allow, n_head=H, kv_lora=R, rope_dim=P, window=window, masked=allow is not None,
                                    sinks=sinks, state=st, **kw))
        return outs
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def absorb_census(be, sources) -> dict:
    """resident absorb-weight bytes of the backend's MLA cache, as tools/mem_census.py walks a backend: unique storages reachable from
    vars(be), minus the storages of the source weights (`sources`, the tensors the graph passes in: those live in the weights cache)"""
    tools = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tools"))
    if not sys.path or sys.path[0] != tools:
        sys.path.insert(0, tools)                                # this repo's census_model, never an older one on PYTHONPATH
    import census_model as CM
    w = CM.Walk()
    w.walk("backend", vars(be))
    src = {("t", t.untyped_storage().data_ptr(), str(t.device)) for t in sources}
    derived = {k: e for k, e in w.storages.items() if k not in src}
    return {"bytes": sum(e["bytes"] for e in derived.values()), "storages": len(derived),
            "entries": len(getattr(be, "_kvb_cache", {}) or {}), "dtypes": sorted({e["dtype"] for e in derived.values()})}


def expected_single_copy(dtype) -> int:
    """bytes of ONE copy of W_UK and W_UV for this layer in `dtype`"""
    return (H * R * NOPE + H * VD * R) * torch.empty(0, dtype=dtype).element_size()


def rel_err(a, b) -> float:
    a, b = a.float(), b.float()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


if __name__ == "__main__":                                       # before / after numbers on any tree: python tests/tools/fixtures/tiny_mla.py
    import kyojin_core.backends.attn_kernels as AK
    AK.triton_attn = fake_triton()
    os.environ["KYOJIN_ATTN_IMPL"] = "triton"
    for combined in (False, True):
        be, w = backend(), weights(combined)
        for s in SEQS:
            run(be, s, w)
        c = absorb_census(be, list(w.values()))
        print(f"{'kv_b' if combined else 'split'}: {c['bytes']} B in {c['storages']} storages, {c['entries']} entries "
              f"{c['dtypes']} (one fp32 copy = {expected_single_copy(torch.float32)} B)")
