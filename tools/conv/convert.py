#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One entry point for EXL3 conversion of an HF model (dense or MoE): wraps tools/conv_generic.py with model auto-detect, bit presets,
a bit plan, split / reuse passthrough, resume and a per-stage / per-block timing report.

  convert.py convert SRC OUT --cal CAL.safetensors [--preset balanced] [--bits attn=4,mlp=3,expert=2.5,head=6]
                     [--plan plan.json] [--split HOST | --split-config F] [--reuse OLD_PACK] [--fresh] [-- extra conv_generic args]
  convert.py detect  SRC                 # what the converter would use, no MLX needed
  convert.py report  OUT                 # timing table of a finished / interrupted run

Needs the `kyojin_mlx` package (conv_arch, conv_capture, ...) importable: next to the repo, or --mlx-root DIR / $KYOJIN_MLX_ROOT. See tools/conv/README.md."""
from __future__ import annotations

import argparse, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)

PRESETS = {            # bits of the linears; head 6 everywhere. a fraction = that share of the parameters / experts gets the next K
    "small":    {"k-attn": 3, "k-mlp": 2, "k-expert": 2, "head-bits": 6},
    "balanced": {"k-attn": 4, "k-mlp": 3, "k-expert": 3, "head-bits": 6},
    "high":     {"k-attn": 5, "k-mlp": 4, "k-expert": 4, "head-bits": 6},
}
BIT_KEYS = {"attn": "k-attn", "mlp": "k-mlp", "expert": "k-expert", "shared": "k-shared", "head": "head-bits"}
# STAGE keys of conv_generic -> report columns. capture = FP forward over the calibration rows, hessian = H accumulation + finalize (damping, Hadamard, Cholesky),
# search = global scale search + LDLQ/Viterbi, pack = trellis packing, io = shard / state writes, load = weights -> layer build / reload.
COLS = ("load", "capture", "hessian", "search", "pack", "io", "other")


def detect(src):
    """Model family and adapter from config.json (pure python)."""
    cfg = json.load(open(os.path.join(src, "config.json")))
    tc = cfg.get("text_config", cfg)
    mt = str(cfg.get("model_type", "")); tmt = str(tc.get("model_type", ""))
    archs = " ".join(cfg.get("architectures", [])).lower()
    n_exp = int(tc.get("num_experts") or tc.get("n_routed_experts") or tc.get("num_local_experts") or 0)
    info = {"model_type": mt or tmt, "layers": int(tc.get("num_hidden_layers", 0)), "hidden": int(tc.get("hidden_size", 0)),
            "experts": n_exp, "vocab": int(tc.get("vocab_size", 0)), "moe": n_exp > 0}
    if mt.startswith("qwen3_5") or tmt.startswith("qwen3_5"):
        info["adapter"] = "qwen3_5"
    elif "ernie" in mt.lower() or "ernie" in archs:
        info["adapter"] = "ernie5_5_moe"
    else:
        info["adapter"] = None
    dims = [info["hidden"], int(tc.get("intermediate_size") or 0), int(tc.get("moe_intermediate_size") or 0)]
    info["dims_ok"] = all(d % 128 == 0 for d in dims if d)          # the quantiser tiles linears by 128 (Hadamard); other linears stay as stored
    return info


def parse_bits(s):
    out = {}
    for part in filter(None, (s or "").split(",")):
        if "=" not in part:
            try:
                v = float(part)
            except ValueError:
                raise AssertionError(f"--bits: unknown key {part!r} (use {','.join(BIT_KEYS)} or a scalar float)")
            for k in ("attn", "mlp", "expert", "shared"):
                out[BIT_KEYS[k]] = v
            continue
        k, _, v = part.partition("=")
        assert k in BIT_KEYS and v, f"--bits: unknown key {k!r} (use {','.join(BIT_KEYS)})"
        out[BIT_KEYS[k]] = float(v)
    return out


def resolve_plan(path):
    """plan_bits.py writes PLAN.json + PLAN.strategy.json (+ PLAN.expert_bits.json for per-expert plans)."""
    base = path[:-len(".json")] if path.endswith(".json") else path
    base = base[:-len(".strategy")] if base.endswith(".strategy") else base
    strat, eb = base + ".strategy.json", base + ".expert_bits.json"
    assert os.path.exists(strat), f"--plan {path}: {strat} not found (tools/conv/plan_bits.py writes it)"
    return strat, (eb if os.path.exists(eb) else None)


def build_args(a, info):
    bits = dict(PRESETS[a.preset]); bits.update(parse_bits(a.bits))
    if not info["moe"]:
        bits.pop("k-expert", None)
    argv = [a.src, a.out, "--cal", a.cal_path]
    for k, v in bits.items():
        argv += [f"--{k}", str(int(v)) if k == "head-bits" else str(float(v))]
    if info["moe"] and a.routed:
        argv += ["--expert-mode", "routed"]
    if a.plan:
        strat, eb = resolve_plan(a.plan)
        argv += ["--strategy", strat] + (["--expert-bits", eb] if eb and info["moe"] else [])
    if a.rows: argv += ["--rows", str(a.rows)]
    if a.cols: argv += ["--cols", str(a.cols)]
    if a.layers: argv += ["--layers", str(a.layers)]
    if a.dtype: argv += ["--dtype", a.dtype]
    if a.split: argv += ["--split-host", a.split]
    if a.split_config: argv += ["--split-config", a.split_config]
    if a.reuse:
        assert info["moe"], "--reuse (--reuse-experts-from) needs a MoE model"
        argv += ["--reuse-experts-from", a.reuse, "--fp-prefix"]
    if a.keep_ckpt:
        argv += ["--keep-ckpt"]
    if a.resume_mode():
        argv += ["--resume"]
    return argv + list(a.extra)


def mlx_setup(root):
    for r in filter(None, (root, os.environ.get("KYOJIN_MLX_ROOT"), os.path.dirname(TOOLS))):
        if os.path.isdir(os.path.join(r, "kyojin_mlx")):
            sys.path.insert(0, r)
            break
    sys.path.insert(0, TOOLS)
    try:
        import kyojin_mlx.conv_arch                                              # noqa: F401
    except ImportError as e:
        raise SystemExit(f"convert.py: kyojin_mlx (the MLX converter modules) is not importable ({e}); pass --mlx-root DIR or set KYOJIN_MLX_ROOT, and install mlx + mlx-lm")


def load_timing(out):
    blocks = []
    p = os.path.join(out, "timing_blocks.jsonl")
    if os.path.exists(p):
        seen = {}
        for ln in open(p):
            if ln.strip():
                r = json.loads(ln); seen[r["block"]] = r                         # a resumed run may rewrite a block: last line wins
        blocks = [seen[k] for k in sorted(seen)]
    tp = os.path.join(out, "timing_total.json")
    total = json.load(open(tp)) if os.path.exists(tp) else None
    return blocks, total


def group(stage):
    g = dict.fromkeys(COLS, 0.0)
    g["load"] = stage.get("load", 0.0)
    g["hessian"] = stage.get("capture.hessian", 0.0) + stage.get("finalize", 0.0)
    g["capture"] = max(stage.get("capture", 0.0) - stage.get("capture.hessian", 0.0), 0.0)
    g["search"] = stage.get("regular", 0.0) + stage.get("ldlq", 0.0) - stage.get("ldlq.pack", 0.0)
    g["pack"] = stage.get("pack", 0.0) + stage.get("ldlq.pack", 0.0)
    g["io"] = stage.get("io", 0.0)
    g["other"] = sum(stage.get(k, 0.0) for k in ("advance", "metrics", "cached"))
    return g


def report(out, quiet=False):
    blocks, total = load_timing(out)
    rows = [{"block": b["block"], "wall": b["wall"], **{k: round(v, 3) for k, v in group(b["stage"]).items()}} for b in blocks]
    tot = {k: round(sum(r[k] for r in rows), 3) for k in ("wall",) + COLS}
    head = None
    if total:                                                                    # whole run minus the blocks: head quantiser, final tensors, assembly
        tg = group(total["stage"])
        head = {k: round(max(tg[k] - tot[k], 0.0), 3) for k in COLS}
        head["head_s"] = round(total["stage"].get("head", 0.0), 3)
    rep = {"blocks": rows, "blocks_total": tot, "outside_blocks": head, "run_total_s": total["total_s"] if total else None,
           "stage_peak_gib": total["stage_peak_gib"] if total else None, "note": "seconds; stages from conv_generic STAGE, per block = delta since the block was opened (overlapped work is attributed to the block that was open)"}
    json.dump(rep, open(os.path.join(out, "timing_report.json"), "w"), indent=1)
    if not quiet:
        cols = ("wall",) + COLS
        print("block " + " ".join(f"{c:>8}" for c in cols))
        for r in rows:
            print(f"{r['block']:>5} " + " ".join(f"{r[c]:8.2f}" for c in cols))
        print(" total " + " ".join(f"{tot[c]:8.2f}" for c in cols))
        if head:
            print("outside the blocks (head + assembly): " + " ".join(f"{c}={head[c]:.2f}" for c in COLS if head[c]) + f"; head quantiser {head['head_s']:.2f}s")
        if total:
            print(f"run total {total['total_s']:.1f}s")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("detect"); d.add_argument("src")
    r = sub.add_parser("report"); r.add_argument("out")
    c = sub.add_parser("convert")
    c.add_argument("src"); c.add_argument("out")
    c.add_argument("--cal", default=None, help="calibration token ids (safetensors with input_ids [rows, cols])")
    c.add_argument("--cal-random", default=None, metavar="ROWS,COLS", help="smoke test only: random token ids as calibration (written to OUT/cal_random.safetensors)")
    c.add_argument("--preset", choices=sorted(PRESETS), default="balanced")
    c.add_argument("--bits", default="", help="overrides: attn=4,mlp=3,expert=2.5,shared=4,head=6")
    c.add_argument("--plan", default=None, help="plan_bits.py output (PLAN.json): per-layer / per-expert bits (PLAN.strategy.json, PLAN.expert_bits.json)")
    c.add_argument("--routed", action="store_true", help="MoE: expert Hessians from the routed tokens (--expert-mode routed)")
    c.add_argument("--split", default=None, help="ssh host of the split worker (conv_generic --split-host)")
    c.add_argument("--split-config", default=None)
    c.add_argument("--reuse", default=None, metavar="OLD_PACK", help="MoE: copy experts whose K is unchanged from a finished pack (--reuse-experts-from)")
    c.add_argument("--rows", type=int, default=0); c.add_argument("--cols", type=int, default=0); c.add_argument("--layers", type=int, default=0)
    c.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default=None)
    c.add_argument("--fresh", action="store_true", help="ignore an interrupted run in OUT/ckpt (default: resume it)")
    c.add_argument("--keep-ckpt", action="store_true")
    c.add_argument("--cpu", action="store_true", help="MLX CPU device + numpy Viterbi (tiny models only: ~0.25 s per tile)")
    c.add_argument("--mlx-root", default=None, help="directory that contains the kyojin_mlx package")
    c.add_argument("--dry-run", action="store_true", help="print the conv_generic command and exit")
    c.add_argument("extra", nargs="*", help="after `--`: passed to conv_generic unchanged")
    argv = list(sys.argv[1:] if argv is None else argv)
    tail = []
    if "--" in argv:                                            # split ourselves: argparse before 3.12 rejects `--` after an optional with a trailing positional list
        i = argv.index("--"); argv, tail = argv[:i], argv[i + 1:]
    a = ap.parse_args(argv)
    a.extra = list(getattr(a, "extra", None) or []) + tail
    if a.cmd == "detect":
        print(json.dumps(detect(a.src), indent=1)); return 0
    if a.cmd == "report":
        report(a.out); return 0
    info = detect(a.src)
    if info["adapter"] is None:
        raise SystemExit(f"convert.py: no converter adapter for model_type {info['model_type']!r}; adapters: qwen3_5 (dense + MoE), ernie5_5_moe. "
                         "A Llama / Qwen3 style dense model needs a new adapter in kyojin_mlx/conv_arch.py (build_layer, quant, embed, head_*).")
    if not info["dims_ok"]:
        print("warning: hidden / intermediate size is not a multiple of 128: those linears stay as stored (not quantised)", file=sys.stderr)
    os.makedirs(a.out, exist_ok=True)
    interrupted = os.path.exists(os.path.join(a.out, "ckpt", "last.json")) and not os.path.exists(os.path.join(a.out, "conv_done.json"))
    a.resume_mode = lambda: interrupted and not a.fresh
    if a.cal_random:
        a._cal_ids = tuple(map(int, a.cal_random.split(",")))
        a.cal = os.path.join(a.out, "cal_random.safetensors")
    assert a.cal, "--cal CAL.safetensors (or --cal-random ROWS,COLS for a smoke test) is required"
    a.cal_path = a.cal
    args = build_args(a, info)
    print(f"model {info['model_type']} adapter={info['adapter']} layers={info['layers']} experts={info['experts']} preset={a.preset} resume={a.resume_mode()}")
    print("conv_generic " + " ".join(args))
    if a.dry_run:
        return 0
    mlx_setup(a.mlx_root)
    import mlx.core as mx
    if a.cpu:
        mx.set_default_device(mx.cpu)
    if a.cal_random:
        import numpy as np
        rows, cols = a._cal_ids
        mx.save_safetensors(a.cal, {"input_ids": mx.array(np.random.default_rng(0).integers(0, info["vocab"], (rows, cols)).astype(np.int32))})
    import conv_generic
    try:
        rc = 0
        conv_generic.main(args)
    except SystemExit as e:
        rc = e.code or 0
    finally:
        if os.path.exists(os.path.join(a.out, "timing_blocks.jsonl")):
            report(a.out)
    return rc


if __name__ == "__main__":
    sys.exit(main())
