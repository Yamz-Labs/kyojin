"""The compass of prompt attention: how close the SERVED attention of T new rows over P stored keys is to the hardware, per kind x KV format, on this card.
No model, synthetic rows.   python tools/levers_attn.py [--kinds full,window,latent,latent-window,sparse,linear] [--rows 512,2048,8192] [--stored 0,8192,32768]
(under gpulock).

percent = best possible time / measured time; best possible = max(needed arithmetic / matmul peak, needed bytes / bandwidth). Needed arithmetic: the
(query, key) pairs the mask leaves (a causal triangle counts half), 2 x width per pair for the score and for the value product; the latent kind takes
the cheaper of its two forms (absorbed query | keys and values decompressed per head). Needed bytes: every visible key and value row read once, as stored.
The split is in percent of the measured time: score and value at the peak, KV bytes at the bandwidth, rest = what no limit explains."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

GQA = dict(n_head=32, n_kv=2, head_dim=128)
WINDOW = 2048
LAT = dict(n_head=64, kv_lora=512, rope_dim=64)
NOPE, VD = 192, 256
SPARSE = dict(heads=64, dim=512, win=128, topk=512)
LIN = dict(hk=16, hv=48, d=128)
PEAK_SHAPES = ((4096, 8192, 8192), (8192, 6656, 19968))              # the matmul peak is the best of both, as tools/levers.py


def pairs(T, P, window=0):
    """visible (query, key) pairs of T rows after P stored keys"""
    if not window:
        return T * P + T * (T + 1) // 2
    return sum(min(window, P + t + 1) for t in range(T))


def need(kind, T, P, key_bytes=2.0, value_bytes=2.0):
    """(score flops, value flops, KV bytes) of one call"""
    if kind in ("full", "window"):
        w = WINDOW if kind == "window" else 0
        n, H, d = pairs(T, P, w), GQA["n_head"], GQA["head_dim"]
        rows = min(P + T, (w + T) if w else P + T)
        return 2 * n * H * d, 2 * n * H * d, rows * GQA["n_kv"] * d * (key_bytes + value_bytes)
    if kind.startswith("latent"):
        w = WINDOW if kind == "latent-window" else 0
        n, H, R, rp, S = pairs(T, P, w), LAT["n_head"], LAT["kv_lora"], LAT["rope_dim"], min(P + T, w + T) if w else P + T
        absorbed = (2 * n * H * (R + rp) + 2 * T * H * NOPE * R, 2 * n * H * R + 2 * T * H * VD * R)
        heads = (2 * n * H * (NOPE + rp) + 2 * S * H * NOPE * R, 2 * n * H * VD + 2 * S * H * VD * R)
        return *min(absorbed, heads, key=sum), S * (R + rp) * key_bytes
    if kind == "sparse":
        H, D = SPARSE["heads"], SPARSE["dim"]
        n = pairs(T, P, SPARSE["win"]) + T * min(SPARSE["topk"], (P + T) // 4)
        return 2 * n * H * D, 2 * n * H * D, (SPARSE["win"] + T + (P + T) // 4) * D * 2
    n, d = T * LIN["hv"], LIN["d"]                      # delta rule: prediction and update | read-out; rows q k v
    return 4 * n * d * d, 2 * n * d * d, T * (2 * LIN["hk"] + LIN["hv"]) * d * 2


class Mac:
    name, latent_formats = "mac", ("fp16",)
    formats = {"fp16": (None, 2, 2), "tq6": ("6:6:4:256", .75, .75), "tq4": ("4:4:4:256", .5, .5)}

    def __init__(self):
        import mlx.core as mx
        from kyojin_core.backends.mlx import MLXBackend
        self.x, self.be, self.half = mx, MLXBackend(), mx.float16

    def rand(self, *s, std=1.0, dtype=None):
        return self.x.random.normal(s).astype(dtype or self.half) * std

    def env(self, fmt):
        os.environ.pop("KYOJIN_TQ", None)
        if self.formats[fmt][0]:
            os.environ["KYOJIN_TQ"] = self.formats[fmt][0]

    def state(self, spec, cap):
        from kyojin_core.backends.mlx_mla import new_state
        return new_state("kv0", spec)

    def rewind(self, st, P):
        if hasattr(st, "trim_to"):
            return st.trim_to(P)
        if hasattr(st, "gk") and st.gk is not None:
            st.gn = P
        elif getattr(st, "lat", None) is not None:
            st.lat, st.kpe = st.lat[:P], st.kpe[:P]

    def arange(self, a, b):
        return self.x.arange(a, b, dtype=self.x.int32)

    def run(self, outs):
        self.x.eval(outs)

    def delta(self, T):
        from kyojin_core.ext.mlx import linattn_delta as L
        mx, h = self.x, LIN
        q, k = (self.rand(1, T, h["hk"], h["d"], std=.08) for _ in range(2))
        v, S = self.rand(1, T, h["hv"], h["d"]), mx.zeros((1, h["hv"], h["d"], h["d"]))
        g, b = mx.random.uniform(.8, 1, (1, T, h["hv"])), mx.random.uniform(0, 1, (1, T, h["hv"]))
        mx.eval(q, k, v, S, g, b)
        return lambda: L.gated_delta_chunked(q, k, v, g, b, S)

    def sparse(self, T, P):
        mx, H, D = self.x, SPARSE["heads"], SPARSE["dim"]
        np_, w = (P + T) // 4, SPARSE["win"]
        q, win, pool = self.rand(1, H, T, D, std=.3), self.rand(1, min(P, w) + T, D, std=.3), self.rand(1, np_, D, std=.3)
        end = mx.maximum((P + mx.arange(T)) // 4, 1)[:, None]
        idx = mx.sort((mx.random.uniform(shape=(T, min(SPARSE["topk"], np_))) * end).astype(mx.int32), axis=-1)[None]
        sk = mx.zeros((H,))
        mx.eval(q, win, pool, idx)
        return lambda: self.be.attn_sparse_prefill(q, win, pool, idx, sk, scale=D ** -.5, win=w)

    def peak(self):
        mx, p = self.x, 0
        for m, k, n in PEAK_SHAPES:
            a, b = self.rand(m, k), self.rand(k, n)
            mx.eval(a, b)
            for _ in range(5):
                t = time.perf_counter(); mx.eval(a @ b); p = max(p, 2 * m * k * n / (time.perf_counter() - t))
        x, best = mx.zeros((1 << 28,), dtype=mx.float32), 1e9
        mx.eval(x)
        for _ in range(12):
            t = time.perf_counter(); mx.eval(x.sum()); best = min(best, time.perf_counter() - t)
        return p, (4 << 28) / best


class Torch:
    formats = {"fp16": (None, 2, 2), "q8": ("8,8", 1, 1), "tq4": ("4,4", .5, .5)}
    latent_formats = ("fp16", "q8")

    def __init__(self):
        import torch
        from kyojin_core.backends.torch_serve import RUNTIMES  # noqa: F401  (registers the runtimes)
        self.x, self.half = torch, torch.float16
        if getattr(torch.version, "hip", None):
            from kyojin_core.backends.torch_rocm import TorchRocmBackend as B
        else:
            from kyojin_core.backends.cuda.backend import CudaBackend as B
        self.be, self.name = B(), "hip" if getattr(torch.version, "hip", None) else "cuda"

    def rand(self, *s, std=1.0, dtype=None):
        return (self.x.randn(*s, device="cuda") * std).to(dtype or self.half)

    def env(self, fmt):
        for k in ("KYOJIN_KV_BITS", "KYOJIN_MLA_KV", "KYOJIN_TQ"):
            os.environ.pop(k, None)
        if self.formats[fmt][0]:
            os.environ["KYOJIN_KV_BITS"] = self.formats[fmt][0]
        if fmt == "q8":
            os.environ["KYOJIN_MLA_KV"] = "q8"

    def state(self, spec, cap):
        return {}

    def rewind(self, st, P):
        if "n" in st:
            st["n"] = P

    def arange(self, a, b):
        return self.x.arange(a, b, device="cuda")

    def run(self, outs):
        self.x.cuda.synchronize()

    def delta(self, T):
        """the stateful part of the layer as served: short conv, delta rule, gated norm"""
        from kyojin_core.backends.torch_ref import TorchRef
        from kyojin_core.graph.rec_rows import delta_rows
        t, h, be, state = self.x, LIN, TorchRef(), {}
        C, dv = (2 * h["hk"] + h["hv"]) * h["d"], h["hv"] * h["d"]
        r = lambda *s: t.randn(*s, device="cuda")
        p = r(T, C), r(T, dv), -t.rand(T, h["hv"], device="cuda") * .1, t.rand(T, h["hv"], device="cuda")
        kw = dict(n_k=h["hk"], n_v=h["hv"], dk=h["d"], dv=h["d"], conv_k=4, eps=1e-6, conv=r(C, 4) * .5, norm=t.ones(h["d"], device="cuda"), gate_act="silu", dtype=t.float32)
        return lambda: delta_rows(be, p, state, **kw)

    def sparse(self, T, P):
        raise NotImplementedError("served inside attn_mla_dsa on this backend")

    def peak(self):
        t, p, bw = self.x, 0, 1e9
        for m, k, n in PEAK_SHAPES:
            a, b = self.rand(m, k), self.rand(k, n)
            for _ in range(5):
                t.cuda.synchronize(); s = time.perf_counter(); a @ b; t.cuda.synchronize(); p = max(p, 2 * m * k * n / (time.perf_counter() - s))
        x = t.zeros(1 << 28, device="cuda")
        for _ in range(12):
            t.cuda.synchronize(); s = time.perf_counter(); x.sum(); t.cuda.synchronize(); bw = min(bw, time.perf_counter() - s)
        return p, (4 << 28) / bw


def calls(c, kind, fmt, T, P, n):
    """n independent served calls of T rows on stores that hold P keys"""
    if kind == "linear":
        f = c.delta(T)
        return [f] * n
    if kind == "sparse":
        f = c.sparse(T, P)
        return [f] * n
    c.env(fmt)
    if kind.startswith("latent"):
        H, R = LAT["n_head"], LAT["kv_lora"]
        kb, vb = c.rand(H, R, NOPE, std=.04), c.rand(H, VD, R, std=.04)
        kw = dict(LAT, window=WINDOW if kind == "latent-window" else 0, rope_base=1e4, k_b=kb, v_b=vb, sinks=None)
        rows = lambda m: (c.rand(m, H * (NOPE + LAT["rope_dim"]), std=.3), c.rand(m, R + LAT["rope_dim"], std=.3))
        spec, fn = {"kind": "kv", "kv_lora": R, "rope_dim": LAT["rope_dim"]}, c.be.attn_mla
    else:
        H, KV, d = GQA["n_head"], GQA["n_kv"], GQA["head_dim"]
        w = WINDOW if kind == "window" else 0
        kw, fn = dict(GQA, window=w), c.be.attn_gqa
        rows = lambda m: (c.rand(m, H * d, std=.5), c.rand(m, KV * d, std=.5), c.rand(m, KV * d))
        spec = {"kind": "kv", "n_kv": KV, "head_dim": d, **({"window": w} if w else {})}
    out, new = [], rows(T)
    c.run(list(new))
    for _ in range(n):
        st = c.state(spec, P + T)
        for a in range(0, P, 4096):
            m = min(4096, P - a)
            c.run([fn(*rows(m), c.arange(a, a + m), state=st, **kw)])

        def one(st=st):
            c.rewind(st, P)
            return fn(*new, c.arange(P, P + T), state=st, **kw)
        c.run([one()])
        out.append(one)
    return out


def measure(c, fs, seconds):
    c.run([f() for f in fs])                             # the first call compiles the kernels of the shape
    best, end = 1e9, time.perf_counter() + seconds
    while True:
        t = time.perf_counter()
        c.run([f() for f in fs])
        best = min(best, (time.perf_counter() - t) / len(fs))
        if time.perf_counter() > end:
            return best


def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A("--kinds", default="full,window,latent,latent-window,sparse,linear"); A("--formats", default=""); A("--rows", default="512,2048,8192")
    A("--stored", default="0,8192,32768"); A("--seconds", type=float, default=.12); A("--budget", type=float, default=30)
    a = ap.parse_args()
    t0 = time.time()
    try:
        c = Mac()
    except ImportError:
        c = Torch()
    peak, bw = c.peak()
    print(f"== {c.name} peak {peak / 1e12:.1f} TFLOP/s bandwidth {bw / 1e9:.0f} GB/s\n{'kind':14}{'KV':6}{'rows':>6}{'stored':>8}{'ms':>9}{'limit %':>9}   score value  kv  rest (% of the time)")
    for kind in a.kinds.split(","):
        fmts = c.formats if kind == "full" else c.latent_formats if kind.startswith("latent") else ("fp16",)
        for fmt in (f for f in fmts if not a.formats or f in a.formats.split(",")):
            for P in map(int, a.stored.split(",")):
                for T in map(int, a.rows.split(",")):
                    if kind == "linear" and P:
                        continue
                    if time.time() - t0 > a.budget:
                        print("budget spent"); return
                    try:
                        s = measure(c, calls(c, kind, fmt, T, P, 4 if T < 1024 else 1), a.seconds)
                    except Exception as e:  # noqa: BLE001
                        print(f"{kind:14}{fmt:6}{T:6}{P:8} SKIP {type(e).__name__} {str(e)[:110]}", flush=True)
                        if os.environ.get("TRACE"):
                            raise
                        continue
                    fs, fv, by = need(kind, T, P, *c.formats[fmt][1:])
                    p = [100 * x / s for x in (fs / peak, fv / peak, by / bw)]
                    print(f"{kind:14}{fmt:6}{T:6}{P:8}{s * 1e3:9.2f}{max(p[0] + p[1], p[2]):9.0f}   {p[0]:5.0f} {p[1]:5.0f} {p[2]:3.0f} {100 - max(p[0] + p[1], p[2]):5.0f}", flush=True)


if __name__ == "__main__":
    main()
