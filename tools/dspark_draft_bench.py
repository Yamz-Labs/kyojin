# SPDX-License-Identifier: MIT
"""DSpark (rnn_hidden Markov) draft microbench: where the ms of one draft go, per op, against the memory-bandwidth floor.

The head is built at the REAL shapes of a pack's config.json (mtp_config + vocab) with random bf16 weights and runs the production code of
spec/heads/markov_rnn_head.DsparkRnnHead (block pass, vocab projection of the block rows, low-rank chain). Timing does not depend on the
weight values; the vocab projection stands in for the pack's own head as a bf16 [V, H] matrix (a quantized pack head reads fewer bytes).

    python tools/dspark_draft_bench.py --config ~/models/inkling2-mini/base/config.json --ctx 1024,8192 --depth 4 [--graph] [--json out.json]

Rows: block (3 layers over B rows + context attention), head_rows (V x H on the drafted rows), chain_step (rnn GEMV + M [V, r] GEMV +
softmax/argmax), draft (the whole fixed-depth draft as the engine calls it), draft_graph (the same captured as one CUDA graph: the launch
overhead share). Each row: median ms, bytes read, GB/s, and the floor ms at --bw GB/s (default: a measured device copy)."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from kyojin_core.spec.heads.markov_rnn_head import DsparkRnnHead  # noqa: E402


def shapes(cfg: dict) -> dict:
    m = cfg.get("mtp_config") or cfg.get("text_config", {}).get("mtp_config")
    tc = cfg.get("text_config", cfg)
    if m is None:
        raise SystemExit("config has no mtp_config")
    return dict(H=int(m["hidden_size"]), L=int(m["num_hidden_layers"]), NH=int(m["num_attention_heads"]), NKV=int(m["num_key_value_heads"]),
                HD=int(m["head_dim"]), FF=int(m["intermediate_size"]), R=int(m.get("markov_rank", 256)), B=int(m.get("block_size", 8)),
                W=int(m.get("sliding_window_size", 1024)), local=[int(i) for i in (m.get("local_layer_ids") or ())],
                taps=len(m.get("target_layer_ids") or ()) or 4, V=int(tc.get("unpadded_vocab_size") or tc.get("vocab_size")),
                theta=float(m.get("rope_theta", 1e6)), eps=float(m.get("rms_norm_eps", 1e-6)))


def build(s: dict, dev, depth: int):
    bf = torch.bfloat16
    g = torch.Generator(device="cpu").manual_seed(0)

    def rn(*shape, sc=0.02, dtype=bf):
        return (torch.randn(*shape, generator=g) * sc).to(dtype).to(dev)
    h = object.__new__(DsparkRnnHead)
    H, NH, NKV, HD, FF, R, V = s["H"], s["NH"], s["NKV"], s["HD"], s["FF"], s["R"], s["V"]
    h.H, h.L, h.NH, h.NKV, h.HD, h.ff, h.eps, h.theta = H, s["L"], NH, NKV, HD, FF, s["eps"], s["theta"]
    h.local, h.window, h.block, h.rank, h.n_taps, h.vocab, h.scale = set(s["local"]), s["W"], s["B"], R, s["taps"], V, HD ** -0.5
    h.dev, h.depth = dev, depth
    f32 = torch.float32
    h.wts = torch.softmax(rn(h.L + 1, h.n_taps, sc=1.0, dtype=f32), -1)
    h.mask_embed, h.norm_w = rn(H, dtype=f32), 1 + rn(H, dtype=f32)
    qd, kvd = NH * HD, NKV * HD
    h.layers = [dict(dn=1 + rn(H, dtype=f32), inn=1 + rn(H, dtype=f32), post=1 + rn(H, dtype=f32), qn=1 + rn(HD, dtype=f32),
                     kn=1 + rn(HD, dtype=f32), knc=1 + rn(HD, dtype=f32), wqkv=rn(qd + 2 * kvd, H), wkvc=rn(2 * kvd, H), wo=rn(H, qd),
                     wgu=rn(2 * FF, H), wd=rn(H, FF), local=l in h.local) for l in range(h.L)]
    h.mnorm = 1 + rn(H, dtype=f32)
    h.w1, h.wj, h.bj = rn(V, R), rn(3 * R, 2 * R + 2 * H), rn(3 * R, dtype=f32)
    emb, head = rn(V, H), rn(V, H)
    h._embed = lambda ids: emb[ids].float().reshape(-1, H)
    h._head_raw = lambda x: torch.nn.functional.linear(x.to(bf), head).float()
    h.M, h.c0 = rn(V, R), rn(V, dtype=f32)
    return h, head


def nbytes(*ts) -> int:
    return sum(t.numel() * t.element_size() for t in ts)


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def timeit(fn, dev, reps: int, warm: int = 3) -> float:
    for _ in range(warm):
        fn()
    sync(dev)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync(dev)
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def launches(fn, dev) -> int | None:
    """device kernels one call of fn launches (torch.profiler; CUDA / ROCm only, None elsewhere or when the profiler is unavailable)"""
    if dev.type != "cuda":
        return None
    try:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            sync(dev)
        return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    except Exception:                                               # noqa: BLE001  (a profiler-less build: the column stays empty)
        return None


def copy_bw(dev) -> float:
    """GB/s of a 512 MiB device-to-device copy (read + write counted as 2x the size)"""
    a = torch.empty(256 * 2 ** 20, dtype=torch.bfloat16, device=dev)
    b = torch.empty_like(a)
    ms = timeit(lambda: b.copy_(a), dev, 10)
    return 2 * nbytes(a) / ms / 1e6


def bench(h, head, s, dev, ctx: int, depth: int, reps: int, graph: bool, bw: float) -> list:
    st = h.new_state(ctx + 64)
    taps = torch.randn(ctx, h.n_taps * h.H, device=dev, dtype=torch.bfloat16)
    h.observe(st, taps, 0)
    pos, anchor = ctx, 11
    B, L = h.block, h.L
    layer_w = sum(nbytes(ly[k]) for ly in h.layers for k in ("wqkv", "wo", "wgu", "wd"))
    kv_ctx = sum(nbytes(st.k[l][:min(ctx, h.window) if h.layers[l]["local"] else ctx]) * 2 for l in range(L))
    rows = []

    def row(name, ms, by, fn=None):
        rows.append(dict(op=name, ctx=ctx, ms=round(ms, 4), mb=round(by / 1e6, 1), gbs=round(by / ms / 1e6, 1) if ms > 0 else None,
                         floor_ms=round(by / bw / 1e6, 4), launches=launches(fn, dev) if fn is not None else None))
    c = {}

    def blk():
        c.update(h._block(st, anchor, pos, depth))
    row("block", timeit(blk, dev, reps), layer_w + kv_ctx, blk)
    hid = c["hid"]
    row("head_rows", timeit(lambda: h._head_raw(hid[1:depth + 1].contiguous()), dev, reps), nbytes(head))
    lat = torch.zeros(h.rank, device=dev, dtype=torch.bfloat16)
    row("M_gemv", timeit(lambda: torch.nn.functional.linear(lat[None], h.M), dev, reps), nbytes(h.M))
    joint = torch.zeros(1, h.wj.shape[1], device=dev, dtype=torch.bfloat16)
    row("rnn_gemv", timeit(lambda: torch.nn.functional.linear(joint, h.wj), dev, reps), nbytes(h.wj))

    def one_step():
        cc = dict(c)
        cc["i"] = 0
        h._chain(st, cc, 1)
    row("chain_step", timeit(one_step, dev, reps), nbytes(h.M) + nbytes(h.wj) + h.rank * 2)
    drf = lambda: h.draft(st, anchor, pos, depth)                    # noqa: E731
    row("draft", timeit(drf, dev, reps), layer_w + kv_ctx + nbytes(head) + depth * (nbytes(h.M) + nbytes(h.wj)), drf)
    if graph and dev.type == "cuda":
        out = {}
        a_dev = torch.full((1,), anchor, device=dev, dtype=torch.long)   # the anchor as a device tensor: no host copy inside the capture

        def dev_only():
            cc = h._block(st, a_dev, pos, depth)
            out["t"] = torch.stack(h._chain(st, cc, depth)[0])
        s_ = torch.cuda.Stream()
        s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_):
            for _ in range(3):
                dev_only()
        torch.cuda.current_stream().wait_stream(s_)
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            dev_only()
        row("draft_graph", timeit(gr.replay, dev, reps), layer_w + kv_ctx + nbytes(head) + depth * (nbytes(h.M) + nbytes(h.wj)))
    return rows


def make_be(name: str, dev):
    """the backend the head's projections run on (DsparkRnnHead._lin: be.linear), None = F.linear"""
    if name == "auto":
        name = "none" if dev.type != "cuda" else ("rocm" if getattr(torch.version, "hip", None) else "cuda")
    if name == "none":
        return None
    if name == "rocm":
        from kyojin_core.backends.torch_rocm import TorchRocmBackend
        return TorchRocmBackend(dev)
    from kyojin_core.backend import get_backend
    return get_backend(name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--ctx", default="1024,8192")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bw", type=float, default=0.0, help="GB/s for the floor column (0 = measured device copy)")
    ap.add_argument("--graph", action="store_true", help="also time the draft captured as one CUDA graph")
    ap.add_argument("--vocab", type=int, default=0, help="override V (a smaller vocab for a CPU smoke run)")
    ap.add_argument("--be", default="auto", help="the backend whose linear serves the projections: auto (the pack's: rocm on a HIP build, cuda "
                    "on CUDA, none on CPU), rocm, cuda, none (F.linear)")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    s = shapes(json.load(open(os.path.expanduser(a.config))))
    if a.vocab:
        s["V"] = a.vocab
    dev = torch.device(a.device)
    bw = a.bw or copy_bw(dev)
    h, head = build(s, dev, a.depth)
    h.be = make_be(a.be, dev)
    out = dict(shapes=s, device=str(dev), name=torch.cuda.get_device_name() if dev.type == "cuda" else str(dev), bw_gbs=round(bw, 1),
               depth=a.depth, be=type(h.be).__name__ if h.be is not None else "none", rows=[])
    for ctx in [int(x) for x in a.ctx.split(",") if x]:
        out["rows"] += bench(h, head, s, dev, ctx, a.depth, a.reps, a.graph, bw)
    print(f"{out['name']}  be {out['be']}  copy {out['bw_gbs']} GB/s  V={s['V']} H={s['H']} L={s['L']} r={s['R']} block={s['B']} depth={a.depth}")
    print(f"{'op':12s} {'ctx':>6s} {'ms':>9s} {'MB':>8s} {'GB/s':>8s} {'floor ms':>9s} {'launches':>9s}")
    for r in out["rows"]:
        print(f"{r['op']:12s} {r['ctx']:6d} {r['ms']:9.4f} {r['mb']:8.1f} {r['gbs'] or 0:8.1f} {r['floor_ms']:9.4f} {r['launches'] or '-':>9}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    main()
