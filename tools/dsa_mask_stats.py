"""Density of the REAL DSA allow masks (k-pool indexer top-k) of a model prefill, for block-sparse attention decisions. ONE load, one --T prefill
in pool chunks; every TorchRef.kpool_indexer call with T > 1 that returns a mask is measured (nothing stored):
  allowed  = mean allowed keys per row (causal AND selection),
  band     = keys of the chunk's causal band (n + T),
  QB union = for query blocks of --qb rows: mean |union of the block's allowed keys| / mean allowed per row (1.0 = rows share their keys),
  KT tiles = for query blocks of --qb rows: fraction of --kt-key tiles of the band touched by any row (cost of a tile-skipping kernel vs the band).
Usage: python tools/dsa_mask_stats.py PACK [--T 8192] [--chunk 2048] [--qb 64] [--kt 64] [--ctx 16384]"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("pack")
ap.add_argument("--T", type=int, default=8192)
ap.add_argument("--chunk", type=int, default=2048)
ap.add_argument("--qb", type=int, default=64)
ap.add_argument("--kt", type=int, default=64)
ap.add_argument("--ctx", type=int, default=16384)
a = ap.parse_args()

import torch  # noqa: E402
from kyojin_core.backends import torch_ref  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.server.graph_engine import load_pack  # noqa: E402

ROWS = []
_orig = torch_ref.TorchRef.kpool_indexer


def _stats(am, n):
    T, N = am.shape[0], n + am.shape[0]
    ar = torch.arange(N, device=am.device)
    m = am[:, :N].bool() & (ar[None, :] <= (n + torch.arange(T, device=am.device))[:, None])
    allowed = m.sum(1).float().mean().item()
    qb, kt = a.qb, a.kt
    nb = T // qb
    blk = m[:nb * qb].reshape(nb, qb, N).any(1)                                # [nb, N] union per query block
    union = blk.sum(1).float().mean().item()
    nt = (N + kt - 1) // kt
    pad = torch.zeros(nb, nt * kt, dtype=torch.bool, device=am.device)
    pad[:, :N] = blk
    tiles = pad.reshape(nb, nt, kt).any(2)
    hi = n + (torch.arange(nb, device=am.device) + 1) * qb                     # causal band of each block (keys < hi)
    band_t = (hi + kt - 1) // kt
    frac = (tiles.sum(1).float() / band_t.float()).mean().item()
    return dict(T=T, n=n, allowed=allowed, band=n + T, union=union / max(allowed, 1.0), tiles=frac)


def _hook(self, cur, qa, **kw):
    out = _orig(self, cur, qa, **kw)
    T = cur.shape[0]
    if T > 1 and out is not None:
        st = kw.get("state") or {}
        n = int(st.get("n", 0)) - T                                             # the indexer advanced its counter past this chunk
        am = out.to_dense_mask(n + T, cur.device) if hasattr(out, "to_dense_mask") else out
        if torch.is_tensor(am) and am.dim() == 2 and am.shape[0] == T:
            ROWS.append(_stats(am, n))
    return out


torch_ref.TorchRef.kpool_indexer = _hook
pk = load_pack(a.pack, "cuda", None)
eng = BatchGraphEngine.from_pack(pk, a.ctx, slots=1)
pool = eng.pool
pool.chunk = a.chunk
pool.close(eng.sid)
rng = random.Random(0)
WORDS = "river stone garden light paper window market silver forest engine morning winter yellow story signal harbor violet number".split()
ids = pk.tokenizer.encode(" ".join(rng.choice(WORDS) for _ in range(4 * a.T)))[:a.T]
for label, toks in (("words", ids), ("random", [rng.randrange(1000, 100000) for _ in range(a.T)])):
    ROWS.clear()
    sid = pool.open()
    try:
        pool.prefill(sid, toks)
    finally:
        pool.close(sid)
    print(f"== {label} prompt: {len(ROWS)} masked indexer calls (qb {a.qb}, kt {a.kt})", flush=True)
    by = {}
    for r in ROWS:
        by.setdefault(r["n"], []).append(r)
    for n, rs in sorted(by.items()):
        f = lambda key: sum(r[key] for r in rs) / len(rs)  # noqa: E731
        print(f"  chunk n={n:6d} layers {len(rs):3d} band {rs[0]['band']:6d} allowed/row {f('allowed'):7.1f} "
              f"QB union x{f('union'):5.2f} KT tiles {f('tiles'):.3f} (min {min(r['tiles'] for r in rs):.3f} max {max(r['tiles'] for r in rs):.3f})", flush=True)
