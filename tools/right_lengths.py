#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Are the logits of the served routes right at every prompt length and row count? A route is chosen by size, so a wrong kernel shows on some lengths only.

  right_lengths.py ref PACK REF.pt [--layers N]     the plain route on the CPU, fp32 weights and fp32 products, one pass over a real text: the logits after every length
                                                    of `lengths()` and after every row that is decoded. No card. Any machine that has the pack; the file serves every card
  right_lengths.py check [PACK] REF.pt [--fast]     the served routes of this machine (CUDA, ROCm, MLX) against it: a fresh prompt of each length, then 1 .. 16 users and
                                                    1 .. 16 rows of one user after a prompt of 1500 tokens. Exit 1 when a value is not finite or an error is over the bound
  right_lengths.py limits                           the row counts where the code changes its route

--layers N keeps the first N layers (real weights, a few GB). The error is |served - fp32| / |fp32| over the vocabulary of one row. The bound is the format's: the same
fp32 pass with the output of every operation rounded to bf16 (8 bits, the coarsest type a served stream or store has) is off by some error on this text;
a served step rounds what goes in, the weight product, and what comes out, so MARGIN = 4 times that. It is written in REF.pt, before any card has run.
Two bounds: no row over MARGIN x the worst row of the bf16 pass (a routed expert that changes places moves one row a lot, there too), and the median of the
prompts, of the users and of the rows of one user each under MARGIN x its median. A length far over its own bf16 error but under the bound is printed as LOOK."""
import argparse
import contextlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path and not any(os.path.isdir(os.path.join(p or ".", "kyojin_core")) for p in sys.path[1:]):
    sys.path.insert(0, ROOT)                                    # PYTHONPATH names another tree: that one is checked
MARGIN = 4.0
PROMPT, ROWS, TOP = 1500, 16, 8193                              # prompt before the decoded rows, most rows of a step, longest prompt
FAST_ROWS = (1, 2, 5, 9, 16)


# ------------------------------------------------------------------------------------------------------------------------------- where routes change
def limits():
    """{what: row counts at which it starts or ends}, read from the tables of the tree that is checked"""
    from kyojin_core.backends import linear_route as L
    out = {}
    for name in ("PROMPT_ROWS_RANGE", "PACKED_GEMM_RANGE"):
        out[name] = sorted({r for steps in getattr(L, name, {}).values() for _n, a, b in steps for r in (a - 1, b) if r})
    out["MULTI_ROW_MAX"] = [getattr(L, "MULTI_ROW_MAX", 16)]
    out["_EXPERT_ROWS"] = sorted({v[0] - 1 for t in getattr(L, "_EXPERT_ROWS", {}).values() for v in t.values() if v[0] > 1})
    try:
        from kyojin_core.backends import caps
        out["splitk_rows, dense_gemv_rows"] = sorted({getattr(p, k) for p in caps._PROFILES.values() for k in ("splitk_rows", "dense_gemv_rows") if getattr(p, k, 0)})
        from kyojin_core.graph import stored_route as S
        out["stored_route"] = sorted({v for k, v in vars(S).items() if k.endswith("_ROWS") and isinstance(v, int)})
    except ImportError:
        pass
    return out


def scaled_rows(shapes):
    """rows from which wdtype_mm.scaled_mm takes a stored bf16 weight [N, K], for each weight shape of the pack"""
    from kyojin_core.backends import wdtype_mm as W
    cs = [getattr(W, k) for k in ("SCALED_ROWS", "SPREAD_ROWS", "NARROW_ROWS", "SPREAD_NARROW_ROWS", "BLOCK_ROWS") if hasattr(W, k)] or [2.0, 0.55]
    return sorted({math.ceil(c * n * k / (n + k)) - 1 for n, k in shapes for c in cs})


def lengths(shapes=(), top=TOP):
    """both sides of every limit: the powers of two (tiles, chunks, sort widths), the tables above, the weight shapes"""
    at = {1 << i for i in range(14)} | {3, 12, 24, 48, 96, 1030, PROMPT} | {r for v in limits().values() for r in v} | set(scaled_rows(shapes))
    return sorted({n for r in at for n in (r, r + 1) if 1 <= n <= top})


def fast(ns):
    """a short form: one length on each side of 8, 64, 512, 2048 and the longest scaled limit region"""
    want = (1, 9, 17, 65, 129, 513, 1030, PROMPT, 2049, 4097)
    return [n for n in ns if n in want]


# ------------------------------------------------------------------------------------------------------------------------------------------ the pack
def _cut_config(raw, n):
    """a config of n layers: the counts, and every list or pattern that has one entry a layer"""
    for t in (raw, raw.get("text_config")):
        if not isinstance(t, dict):
            continue
        had = 0
        for k in list(t):
            if k in ("n_layers", "num_hidden_layers") or k.endswith(".block_count"):
                had, t[k] = int(t[k]), n
        for k, v in list(t.items()):
            if had > n and isinstance(v, (list, str)) and len(v) == had:
                t[k] = v[:n]
        d = t.get("dsa")
        if isinstance(d, dict) and isinstance(d.get("sharing"), str):
            d["sharing"] = ",".join(d["sharing"].split(",")[:n])
    return raw


@contextlib.contextmanager
def cut(pack, n):
    """the first n layers of a pack: links to its files, a short config and index. A GGUF keeps its file, the config of its graph is cut"""
    pack = os.path.abspath(os.path.expanduser(pack))
    if not n:
        yield pack
        return
    if os.path.isfile(pack) or not any(f.endswith(".safetensors") for f in os.listdir(pack)):
        from kyojin_core.add import wire
        from kyojin_core.weights.pack_descriptor import PackDescriptor
        real = [(wire, "graph_config", wire.graph_config), (PackDescriptor, "graph_cfg", PackDescriptor.graph_cfg)]     # the torch loader, the MLX one
        for o, k, f in real:
            setattr(o, k, lambda c, f=f: _cut_config(dict(f(c)), n))
        try:
            yield pack
        finally:
            for o, k, f in real:
                setattr(o, k, f)
        return
    with tempfile.TemporaryDirectory(prefix="right_lengths_", dir=os.environ.get("KYOJIN_SCRATCH") or None) as d:
        for f in os.listdir(pack):
            src, dst = os.path.join(pack, f), os.path.join(d, f)
            if f.endswith(".index.json"):
                j = json.load(open(src))
                far = [k for k in j["weight_map"] if (m := re.search(r"(?:^|\.)layers\.(\d+)\.", k)) and not re.search(r"mtp|vision|visual", k) and int(m[1]) >= n]
                for k in far:
                    del j["weight_map"][k]
                json.dump(j, open(dst, "w"))
            elif f in ("config.json", "params.json"):
                json.dump(_cut_config(json.load(open(src)), n), open(dst, "w"))
            else:
                os.symlink(src, dst)
        yield d


def text():
    """a real text, the same for everyone who holds the reference file: its token ids are in there"""
    out = []
    for d, _, fs in sorted(os.walk(os.path.join(ROOT, "docs"))):
        out += [open(os.path.join(d, f), encoding="utf-8").read() for f in sorted(fs) if f.endswith(".md")]
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------------------------------------------- the reference
def plain_weights(ws, device):
    """name -> fp32 tensor of any stored safetensors format, by the reference decoders (no kernel of a card)"""
    import numpy as np
    import torch
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.ref.exl3 import dequant_parts
    from kyojin_core.weights import vendor_input as VI
    from kyojin_core.weights.array_bind import ArrayKit, tensor_f32
    from kyojin_core.weights.formats import NP_DTYPE
    from kyojin_core.weights.pack_descriptor import PackDescriptor
    from kyojin_core.weights.pack_bind import _FdPool, _st_prefix, _WsCheckpoint
    from kyojin_core.weights.pack_ops import per_expert_pattern
    o, ck, cache = get_ops("torch"), [], {}

    def one(t):
        if t.fmt == "exl3":
            return dequant_parts(o, {k: torch.from_numpy(v.view().reshape(-1).view(v.meta.get("dtype") or NP_DTYPE[v.fmt]).reshape(v.shape).copy()) for k, v in t.parts.items() if k != "bias"})
        if t.fmt in ("i64", "i32"):                              # offsets of a table
            return torch.from_numpy(np.frombuffer(np.ascontiguousarray(t.view()).tobytes(), t.fmt.replace("i", "int"))).reshape(tuple(t.shape)).clone()
        if len(t.shape) == 2 and t.shape[0] > 1 << 24:           # a table of n-grams: read by rows
            return ArrayKit(o).RowTable(t)
        if t.fmt == "exl3_rows":
            return ArrayKit(o).DeviceRows(t, device)[torch.arange(int(t.shape[0]))].float()
        pre = _st_prefix(str(getattr(t, "native", "") or "")) if t.fmt in ("u8", "i8", "f8_e4m3", "f8_e5m2") else None
        if pre is not None:
            if not ck:
                ck.append(_WsCheckpoint(ws, _FdPool(), PackDescriptor.raw_config_json(str(t.loc[0])) if t.loc else {}))
            return torch.from_numpy(VI.load_linear(ck[0], pre).astype("float32"))
        return tensor_f32(o, t, device)

    def w(name):
        if name not in cache:
            if name in ws:
                cache[name] = one(ws.get(name))
            else:
                pe = per_expert_pattern(ws, name) if ".moe.experts." in name else None
                cache[name] = pe and torch.stack([one(ws.get(pe[0].format(E=e))) for e in range(pe[1])])
        return cache[name]
    return w


def make_ref(a):
    os.environ.update(KYOJIN_SPEC="0", KYOJIN_KV_DISK_OFF="1", KYOJIN_TORCH_STREAM="fp32", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    import torch
    from kyojin_core.backends import torch_weights_backend as B
    from kyojin_core.graph.sessions import SessionPool
    from kyojin_core.server.graph_engine import load_pack
    from kyojin_core.add import wire
    wire.torch_weights = plain_weights
    B.KIT.dense = B.KIT.big = torch.float32                      # a stored weight is widened as it is, never rounded to 16 bits
    t0 = time.time()
    with cut(a.pack, a.layers) as p, torch.no_grad():
        pk = load_pack(p, "cpu", None)
        wide, inner = {}, pk.weights

        def weights(name):
            if name not in wide:
                w = inner(name)
                if hasattr(w, "cap") and hasattr(w, "cache"):    # a stack of experts read one by one, as fp32; few are kept, the prompt goes in two chunks
                    w.cap, w.dtype = 8, torch.float32
                wide[name] = w.float() if torch.is_tensor(w) and w.is_floating_point() else w
            return wide[name]
        names = [w for n in pk.graph.nodes for w in n.weights.values() if isinstance(w, str)]
        shapes = {tuple(w.shape) for w in map(weights, names) if torch.is_tensor(w) and w.dim() == 2 and max(w.shape) <= 32768}
        ids = pk.tokenizer.encode(text())
        top = min(a.top, len(ids) - 1)
        ns = lengths(shapes, top)
        at = sorted(set(ns) | {n for n in range(PROMPT + 1, PROMPT + ROWS + 2) if n <= top})
        out = {"pack": os.path.abspath(os.path.expanduser(a.pack)).replace(os.path.expanduser("~"), "~", 1), "ids": ids[:top + 1], "layers": a.layers, "lengths": ns, "shapes": sorted(shapes), "blocks": sorted({n.block for n in pk.graph.nodes})}
        print(f"{len(pk.graph.nodes)} nodes, {len(at)} rows up to {top}, load {time.time() - t0:.0f} s", flush=True)

        def r8(o):
            if torch.is_tensor(o):
                return o.bfloat16().to(o.dtype) if o.is_floating_point() else o
            return type(o)(map(r8, o)) if type(o) in (tuple, list) else o
        for kind in ("fp32", "bf16"):
            t0 = time.time()
            pool = SessionPool(pk.graph, pk.backend, weights, pk.new_state, max_ctx=top + 8, max_sessions=1, chunk=top // 2 + 1)
            pool._keep_rows = lambda: True                       # the head node sees every row and computes those of `at`
            if kind == "bf16":
                pool.patches = {n.id: r8 for n in pk.graph.nodes}
            sid, rows, head = pool.open(), {}, type(pk.backend).lm_head

            def lm_head(x, **kw):
                a0 = int(pool.sess[sid]["pos"])
                for n in at:
                    if a0 < n <= a0 + x.shape[0]:
                        rows[n] = head(pk.backend, x[n - a0 - 1:n - a0], **kw).float().reshape(-1).clone()
                y = head(pk.backend, x[-1:], **kw)
                print(f"  {kind}: {a0 + x.shape[0]} tokens, {time.time() - t0:.0f} s", flush=True)
                return y
            pk.backend.lm_head = lm_head
            pool.prefill(sid, ids[:top])
            if kind == "bf16":
                rows = {n: r8(v) for n, v in rows.items()}
            assert sorted(rows) == at
            out[kind] = rows
            pool.close(sid)
            print(f"{kind} {time.time() - t0:.0f} s, finite {all(bool(torch.isfinite(v).all()) for v in rows.values())}", flush=True)
    noise = {n: err(out["bf16"][n], r) for n, r in out["fp32"].items()}
    out["noise"], out["bound"], out["typical"] = noise, MARGIN * max(noise.values()), MARGIN * statistics.median(noise.values())
    del out["bf16"]
    torch.save(out, a.ref)
    v = sorted(noise.values())
    print(f"bf16 rounding of every operation: error median {v[len(v) // 2]:.1e}, max {v[-1]:.1e} -> bounds {out['typical']:.1e} (median), {out['bound']:.1e} (a row)")
    return 0


def err(y, r):
    y, r = y.float().cpu().reshape(-1)[:r.numel()], r[:y.numel()]
    e = float((y - r).norm() / r.norm())
    return e if math.isfinite(e) else float("inf")


# ------------------------------------------------------------------------------------------------------------------------------------ the served routes
class Watch:
    """names the first operation of a prompt whose output is not finite. The flags stay on the card until `read`"""

    def __init__(self, finite):
        from kyojin_core.graph.exec import Executor
        self.C, self.real, self.finite, self.seen, self.on = Executor, Executor._run_node, finite, [], True
        me = self

        def run(ex, n, vals):
            r = me.real(ex, n, vals)
            if me.on:
                me.seen += [(n.id, n.block, f) for o in n.outs if (f := me.finite(vals.get(o))) is not None]
            return r
        Executor._run_node = run

    def read(self, host):
        bad = [(i, b) for (i, b, _), ok in zip(self.seen, host([f for *_, f in self.seen])) if not ok]
        self.seen = []
        return bad

    def close(self):
        self.C._run_node = self.real


class Torch:
    def __init__(self, p, ctx, users):
        import torch
        from kyojin_core.server import alloc
        from kyojin_core.server.batch_engine import BatchGraphEngine
        from kyojin_core.server.graph_engine import load_pack
        self.t = torch
        with contextlib.suppress(AttributeError, TypeError):
            alloc.apply_default()
        self.pk = load_pack(p, "cuda", None)
        self.pool = (e := BatchGraphEngine.from_pack(self.pk, ctx, slots=users)).pool
        if e.sid is not None:
            self.pool.close(e.sid)
        self.name = f"{type(self.pk.backend).__name__} on {torch.cuda.get_device_name(0)}, chunk {self.pool.chunk}"

    def finite(self, o):
        return self.t.isfinite(o).all() if self.t.is_tensor(o) and o.is_floating_point() else None

    def host(self, fs):
        return self.t.stack(fs).tolist() if fs else []

    def prompt(self, ids):
        s = self.pool.open()
        return s, self.pool.prefill(s, ids).detach().float().cpu()

    def users(self, toks):
        """one step of several users: {user: token} -> {user: logits}"""
        return {s: v.detach().float().cpu() for s, v in self.pool.decode_batch(toks).items()}

    def rows(self, s, ids):
        """the logits after the last of `ids`, fed as one step of one user"""
        return self.pool.step_mixed([(s, ids, True)])[s].detach().float().cpu().reshape(-1, self.vocab)[-1]

    def close(self, s):
        self.pool.close(s)


class Mlx:
    def __init__(self, p, ctx, users):
        os.environ.setdefault("KYOJIN_MAC_SPEC", "0")
        from kyojin_core.backends import mlx_buffers
        mlx_buffers.apply()
        import mlx.core as mx
        from kyojin_core import device
        from kyojin_core.engine import state_kinds  # noqa: F401
        from kyojin_core.server.mlx_engine import stepper_builder
        from kyojin_core.server.mlx_meta import load_meta
        device.install("mlx")
        meta = load_meta(p)
        fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
        self.mx, self.first = mx, fac(meta.path, meta.cfg, cap=ctx, chunk=8192)()
        self.name = f"MLX, chunk {getattr(self.first, 'chunk', 8192)}"

    def finite(self, o):
        mx = self.mx
        return mx.isfinite(o).all() if isinstance(o, mx.array) and mx.issubdtype(o.dtype, mx.floating) else None

    def host(self, fs):
        return self.mx.stack(fs).tolist() if fs else []

    def out(self, y):
        import numpy as np
        import torch
        return torch.from_numpy(np.array(y.astype(self.mx.float32)))

    def prompt(self, ids):
        s = self.first.rebuild()
        return s, self.out(s.prefill(list(ids))).reshape(-1, self.vocab)[-1]

    def users(self, toks):
        from kyojin_core.backends import mlx_batch_decode as BD
        if len(toks) == 1:
            (s, t), = toks.items()
            return {s: self.out(s.step([t])).reshape(-1, self.vocab)[-1]}
        y = BD.batch_step(list(toks), list(toks.values()))
        y = self.out(y[1]).reshape(len(toks), -1)                # (tokens, logits)
        return dict(zip(toks, y))

    def rows(self, s, ids):
        return self.out(s.verify_rows(list(ids))).reshape(-1, self.vocab)[-1]

    def close(self, s):
        pass


def check(a):
    os.environ.setdefault("KYOJIN_KV_DISK_OFF", "1")
    os.environ.setdefault("KYOJIN_SPEC", "0")
    import torch
    ref = torch.load(a.ref, weights_only=False)
    ids, R, bound = ref["ids"], ref["fp32"], ref["bound"]
    a.pack = a.pack or ref["pack"]
    if not os.path.exists(os.path.expanduser(a.pack)):
        print(f"no pack {os.path.basename(a.pack)} on this machine")
        return 77
    ns = fast(ref["lengths"]) if a.fast else ref["lengths"]
    if a.lengths:
        ns = [int(n) for n in a.lengths.split(",")]
    rows = FAST_ROWS if a.fast else range(1, ROWS + 1)
    typical = ref.get("typical") or MARGIN * statistics.median(ref["noise"].values())
    t0, bad, worst, every = time.time(), [], {}, {}
    with cut(a.pack, ref["layers"]) as p:
        E = (Mlx if sys.platform == "darwin" else Torch)(p, max(max(ns), PROMPT + ROWS) + 64, 1 if a.no_rows else ROWS)
        E.vocab = next(iter(R.values())).numel()
        print(f"{E.name}, load {time.time() - t0:.0f} s, bound {bound:.1e}", flush=True)
        t0, w = time.time(), Watch(E.finite)

        def one(kind, n, row, y, where=()):
            e = err(y, R[row])
            g = re.sub(r"^\d+ ", "", kind)
            worst[g] = max(worst.get(g, (0.0, "")), (e, f"{kind} {n}"))
            every.setdefault(g, []).append(e)
            if where or not e <= bound:
                bad.append((kind, n))
                print(f"WRONG {kind} {n}: error {e:.1e}, bf16 {ref['noise'][row]:.1e}" + (f", not finite from {where[0][0]} ({where[0][1]}), {len(where)} outputs" if where else ""), flush=True)
            elif a.verbose or e > max(typical, MARGIN * ref["noise"][row]):
                print(f"{'LOOK' if e > max(typical, MARGIN * ref['noise'][row]) else '    '} {kind} {n}: error {e:.1e}, bf16 {ref['noise'][row]:.1e}")
        for n in ns:
            s, y = E.prompt(ids[:n])
            one("prompt", n, n, y, w.read(E.host))
            E.close(s)
        w.on = False                                             # a captured step holds no launch of ours
        if not a.no_rows:
            U = [E.prompt(ids[:PROMPT + i])[0] for i in range(ROWS)]    # user i is i tokens further in the same text
            at = [PROMPT + i for i in range(ROWS)]
            for k in rows:
                for turn in range(2):                            # the second step of a row count runs the captured graph
                    if max(at[:k]) + 1 not in R:
                        break
                    y = E.users({U[i]: ids[at[i]] for i in range(k)})
                    for i in range(k):
                        at[i] += 1
                        one(f"{k} users, user", i, at[i], y[U[i]])
                over = [i for i in range(ROWS) if at[i] + 2 not in R]
                for i in over:                                   # out of reference rows: from the prompt again
                    E.close(U[i])
                    U[i], at[i] = E.prompt(ids[:PROMPT + i])[0], PROMPT + i
            for s in U:
                E.close(s)
            for k in rows:
                s = E.prompt(ids[:PROMPT])[0]
                one("rows of one user", k, PROMPT + k, E.rows(s, ids[PROMPT:PROMPT + k]))
                E.close(s)
        w.close()
    mid = {g: statistics.median(v) for g, v in every.items()}
    bad += [(g, "median") for g, m in mid.items() if not m <= typical]
    print(f"{'WRONG ' + str(len(bad)) if bad else 'RIGHT'}: {len(ns)} lengths up to {max(ns)}, " + "; ".join(f"{g} error {mid[g]:.1e}, max {e:.1e} ({n})" for g, (e, n) in worst.items())
          + f"; bounds {typical:.1e}, {bound:.1e}; {time.time() - t0:.0f} s")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="do", required=True)
    r = sub.add_parser("ref")
    c = sub.add_parser("check")
    for q in (r, c):
        q.add_argument("pack", **({"nargs": "?"} if q is c else {}))
        q.add_argument("ref")
    r.add_argument("--layers", type=int, default=0)
    r.add_argument("--top", type=int, default=TOP)
    c.add_argument("--fast", action="store_true")
    c.add_argument("--no-rows", action="store_true", help="the prompts only")
    c.add_argument("--lengths", help="these prompt lengths only (they must be in the reference)")
    c.add_argument("--verbose", action="store_true")
    sub.add_parser("limits")
    a = ap.parse_args(argv)
    if a.do == "limits":
        for k, v in limits().items():
            print(k, v)
        return 0
    return make_ref(a) if a.do == "ref" else check(a)


if __name__ == "__main__":
    sys.exit(main())
