#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Unified Kyojin V2.1 conversion + optional decensoring pipeline.

One factored entry point for any HF / Mistral-native / GGUF checkpoint:
  pipeline.py inspect SRC [--target mac|strix|rtx|all]
  pipeline.py run     SRC OUT --target mac|strix|rtx [--format auto|native|exl3|bf16]
                      [--preset small|balanced|high] [--bits ...] [--plan PLAN.json]
                      [--decensor none|sidecar|fold] [--ablit-spec PATH]
                      [--gate-off OFF.json --gate-on ON.json | --gate-url URL --gate-n 100]
                      [--dry-run] [--resume]
  pipeline.py verify  OUT

Design:
  1. inspect  : pure-Python detection (config.json / params.json / safetensors headers / .gguf),
                exact byte breakdown, per-host memory fit, and recommended conversion format.
  2. convert  : zero-copy native pack (MXFP4/EXL3/GGUF), EXL3 via tools/conv/convert.py, or BF16 copy.
  3. decensor : optional refusal-direction ablation via kyojin_core.ablit (sidecar ablit.json or
                offline shard-by-shard weight fold W <- W - w * (R^T R) W into residual writers).
  4. gate     : quality gate via tools/approx_eval.py (accuracy drop <= 0.02, paired sign test)
                + optional tools/decensor/accept.py check -> stamped into kyojin_pack.json.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
REPO = os.path.dirname(TOOLS)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

MANIFEST_VERSION = "kyojin-pack/1"

# Usable model-weight budgets (GiB) leaving headroom for KV cache + runtime workspace.
HOST_BUDGET_GIB = {
    "mac": 215.0,    # Mac Studio M5 Ultra 256 GB UMA (202 GiB at 1M ctx)
    "strix": 110.0,  # Strix Halo 128 GB UMA
    "rtx": 21.0,     # RTX 3090 24 GB VRAM
}

_GIB = 1024 ** 3


def _read_safetensors_header(path: str) -> dict[str, Any]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n).decode("utf-8"))


def _scan_weights(src: str) -> dict[str, Any]:
    """Scan safetensors headers or GGUF files in `src` without loading tensor data."""
    st_files = sorted(glob.glob(os.path.join(src, "*.safetensors")))
    gguf_files = sorted(glob.glob(os.path.join(src, "*.gguf")))
    if gguf_files and not st_files:
        total = sum(os.path.getsize(p) for p in gguf_files)
        return {
            "weight_format": "gguf",
            "n_shards": len(gguf_files),
            "total_bytes": total,
            "experts_bytes": 0,
            "vision_bytes": 0,
            "trunk_bytes": total,
            "dtypes": {"gguf": total},
        }

    total = experts = vision = 0
    dtypes: dict[str, int] = {}
    has_exl3 = False
    has_mxfp4 = False
    for p in st_files:
        hdr = _read_safetensors_header(p)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            lo, hi = meta["data_offsets"]
            sz = int(hi) - int(lo)
            dt = str(meta.get("dtype", "unknown"))
            total += sz
            dtypes[dt] = dtypes.get(dt, 0) + sz
            nl = name.lower()
            if "trellis" in nl or "suh" in nl or "svh" in nl:
                has_exl3 = True
            if "qscale" in nl or dt in ("U8", "F4", "FP4", "E2M1"):
                if "expert" in nl or "w1_weight" in nl or "w2_weight" in nl:
                    has_mxfp4 = True
            if "vision" in nl or "pixtral" in nl or "mm_projector" in nl or "multi_modal" in nl:
                vision += sz
            elif "expert" in nl and "shared" not in nl and "router" not in nl and "gate" not in nl:
                experts += sz

    if has_exl3:
        fmt = "exl3"
    elif has_mxfp4:
        fmt = "mxfp4"
    elif st_files:
        fmt = "bf16" if dtypes.get("BF16", 0) >= dtypes.get("F16", 0) else "f16"
    else:
        fmt = "unknown"

    return {
        "weight_format": fmt,
        "n_shards": len(st_files),
        "total_bytes": total,
        "experts_bytes": experts,
        "vision_bytes": vision,
        "trunk_bytes": max(0, total - experts - vision),
        "dtypes": dtypes,
    }


def inspect_model(src: str, target: str = "all") -> dict[str, Any]:
    """Pure-Python inspection of any model directory (HF config.json, Mistral params.json, GGUF)."""
    cfg_path = os.path.join(src, "config.json")
    params_path = os.path.join(src, "params.json")
    cfg: dict[str, Any] = {}
    source_kind = "unknown"
    if os.path.isfile(params_path):
        cfg = json.load(open(params_path))
        source_kind = "mistral_native"
    elif os.path.isfile(cfg_path):
        cfg = json.load(open(cfg_path))
        source_kind = "hf"

    tc = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    mt = str(cfg.get("model_type") or tc.get("model_type") or "")
    archs = " ".join(cfg.get("architectures", []) if isinstance(cfg.get("architectures"), list) else []).lower()

    if source_kind == "mistral_native" and ("hybrid_layer_pattern" in cfg or "gdp" in cfg):
        family = "mistral_large5"
        layers = len(str(cfg.get("hybrid_layer_pattern", ""))) // 2 or int(cfg.get("n_layers", 0))
        hidden = int(cfg.get("dim", 0))
        experts = int((cfg.get("moe") or {}).get("num_experts", 0))
        vocab = int(cfg.get("vocab_size", 0))
        has_vision = bool(cfg.get("vision_encoder"))
    else:
        if mt.startswith("qwen3_5") or "qwen3_5" in archs:
            family = "qwen3_5"
        elif "ernie" in mt.lower() or "ernie" in archs:
            family = "ernie5_5_moe"
        elif "deepseek" in mt.lower() or "deepseek" in archs:
            family = "deepseek"
        elif "glm" in mt.lower() or "glm" in archs:
            family = "glm"
        elif "lfm" in mt.lower() or "lfm" in archs:
            family = "lfm2"
        elif "mistral" in mt.lower() or "mistral" in archs:
            family = "mistral_large5"
        else:
            family = mt or "generic"
        layers = int(tc.get("num_hidden_layers") or cfg.get("n_layers") or 0)
        hidden = int(tc.get("hidden_size") or cfg.get("dim") or 0)
        experts = int(tc.get("num_experts") or tc.get("n_routed_experts") or tc.get("num_local_experts") or 0)
        vocab = int(tc.get("vocab_size") or cfg.get("vocab_size") or 0)
        has_vision = bool(cfg.get("vision_config") or cfg.get("vision_encoder"))

    w = _scan_weights(src)
    total_gib = w["total_bytes"] / _GIB
    trunk_gib = w["trunk_bytes"] / _GIB
    experts_gib = w["experts_bytes"] / _GIB
    vision_gib = w["vision_bytes"] / _GIB

    targets = list(HOST_BUDGET_GIB) if target == "all" else [target]
    fit: dict[str, dict[str, Any]] = {}
    for host in targets:
        budget = HOST_BUDGET_GIB[host]
        if w["weight_format"] in ("mxfp4", "exl3", "gguf"):
            if total_gib <= budget:
                action = "native_direct"
                offload_pct = 0.0
            elif experts_gib > 0 and (trunk_gib < budget):
                need_offload = max(0.0, (trunk_gib + experts_gib) - budget)
                offload_pct = round(100.0 * need_offload / experts_gib, 2) if experts_gib else 100.0
                action = "native_ssd_cold_experts" if offload_pct < 60.0 else "exl3_requant"
            else:
                action = "does_not_fit"
                offload_pct = 100.0
        else:
            action = "native_bf16" if total_gib <= budget else "exl3_quant"
            offload_pct = 0.0
        fit[host] = {
            "budget_gib": budget,
            "fits_resident": total_gib <= budget,
            "recommended_action": action,
            "cold_expert_offload_pct": offload_pct,
        }

    return {
        "source": os.path.abspath(src),
        "source_kind": source_kind,
        "family": family,
        "layers": layers,
        "hidden": hidden,
        "experts": experts,
        "moe": experts > 0,
        "vocab": vocab,
        "has_vision": has_vision,
        "weight_format": w["weight_format"],
        "n_shards": w["n_shards"],
        "total_gib": round(total_gib, 3),
        "trunk_gib": round(trunk_gib, 3),
        "experts_gib": round(experts_gib, 3),
        "vision_gib": round(vision_gib, 3),
        "dtypes": w["dtypes"],
        "fit": fit,
    }


def _stage_path(out: str, name: str) -> str:
    return os.path.join(out, ".stages", f"{name}.json")


def _stage_done(out: str, name: str, resume: bool) -> dict[str, Any] | None:
    p = _stage_path(out, name)
    if resume and os.path.isfile(p):
        return json.load(open(p))
    return None


def _write_stage(out: str, name: str, data: dict[str, Any]) -> None:
    d = os.path.join(out, ".stages")
    os.makedirs(d, exist_ok=True)
    with open(_stage_path(out, name), "w") as f:
        json.dump(data, f, indent=2)


def _link_or_copy(src_file: str, dst_file: str, copy_only: bool = False) -> str:
    if os.path.lexists(dst_file):
        os.remove(dst_file)
    if not copy_only:
        try:
            os.link(src_file, dst_file)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src_file, dst_file)
    return "copy"


def _stage_convert(src: str, out: str, info: dict[str, Any], target: str, fmt: str,
                   preset: str, bits: str, plan: str | None, cal: str | None,
                   copy_weights: bool, dry_run: bool, cal_random: str | None = None) -> dict[str, Any]:
    resolved_fmt = fmt
    if resolved_fmt == "auto":
        rec = info["fit"][target]["recommended_action"]
        if rec in ("native_direct", "native_ssd_cold_experts"):
            resolved_fmt = "native"
        elif rec == "native_bf16":
            resolved_fmt = "bf16"
        else:
            resolved_fmt = "exl3"

    if resolved_fmt == "exl3":
        if not cal and not cal_random and not dry_run:
            raise ValueError("exl3 conversion requires --cal CAL.safetensors (or --cal-random ROWS,COLS for a smoke test)")
        cmd = [sys.executable, os.path.join(HERE, "convert.py"), "convert", src, out, "--preset", preset]
        if cal:
            cmd += ["--cal", cal]
        if cal_random:
            cmd += ["--cal-random", cal_random]
        if bits:
            cmd += ["--bits", bits]
        if plan:
            cmd += ["--plan", plan]
        if dry_run:
            return {"format": "exl3", "dry_run": True, "cmd": cmd}
        subprocess.run(cmd, check=True)
        return {"format": "exl3", "dry_run": False, "cmd": cmd}

    # native or bf16 pack assembly (hardlink by default; copy if folding weights in-place)
    os.makedirs(out, exist_ok=True)
    files = []
    for entry in sorted(os.listdir(src)):
        sp = os.path.join(src, entry)
        if not os.path.isfile(sp) or entry.startswith("."):
            continue
        dp = os.path.join(out, entry)
        if dry_run:
            files.append({"name": entry, "mode": "dry_run"})
        else:
            mode = _link_or_copy(sp, dp, copy_only=copy_weights and entry.endswith(".safetensors"))
            files.append({"name": entry, "mode": mode})
    return {"format": resolved_fmt, "dry_run": dry_run, "n_files": len(files), "copy_weights": copy_weights}


def _native_writer_names(out: str, target_map: dict[str, tuple[int, float]]) -> dict[str, tuple[int, float]]:
    """spec writer names are the graph's canonical weight names; a checkpoint stores them under its own (HF) names. Map each canonical name through
    the weight-name table of the pack (weights/source.open_weights); a name the table does not know is kept as is (native packs already use it)."""
    try:
        from kyojin_core.weights.source import open_weights
        from kyojin_core.add.wire import family_for
        cfg = json.load(open(os.path.join(out, "config.json")))
        ws = open_weights(out, family=family_for(cfg.get("model_type") or (cfg.get("text_config") or {}).get("model_type")))
        tens = getattr(ws, "_t", {})
    except Exception:
        return target_map
    res: dict[str, tuple[int, float]] = {}
    for nm, v in target_map.items():
        t = tens.get(nm)
        res[(getattr(t, "native", None) or nm)] = v
    return res


def _fold_safetensors_dir(out: str, ablit_spec: str, writers: list[str] | None = None) -> dict[str, Any]:
    """Stream safetensors shards in `out` and fold refusal direction(s) into residual-writer matrices.

    For each writer matrix W [d, in] (or [in, d]) at layer L:
      W_new = W - w * (R^T (R W))
    Uses torch when available (full BF16 support), else pure numpy (F16/F32).
    """
    from kyojin_core import ablit
    sp, R_np = ablit.read_spec_np(ablit_spec)
    hidden = int(R_np.shape[-1])
    attn_w = [float(x) for x in sp["attn_w"]]
    mlp_w = [float(x) for x in sp["mlp_w"]]

    # Build writer_name -> (layer, weight) map from v2 spec sites or explicit list.
    target_map: dict[str, tuple[int, float]] = {}
    if sp.get("sites"):
        for s in sp["sites"]:
            L = int(s["layer"])
            w = float(s["w"])
            if w == 0.0:
                continue
            for nm in s.get("writers", []):
                target_map[nm] = (L, w)
    elif writers:
        for nm in writers:
            # Infer layer index from `layers.<L>.` if present.
            L = 0
            parts = nm.split(".")
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    L = int(parts[i + 1]); break
            is_attn = any(k in nm for k in ("attention", "attn", "o_proj", "wo"))
            w = (attn_w[L] if is_attn else mlp_w[L]) if L < len(attn_w) else 0.0
            if w != 0.0:
                target_map[nm] = (L, w)

    if not target_map:
        raise ValueError("fold mode requires v2 ablit.json with `sites[].writers` (or explicit writer names)")

    target_map = _native_writer_names(out, target_map)   # graph (canonical) writer names -> the checkpoint's own tensor names

    try:
        import torch
        from safetensors.torch import load_file as st_load, save_file as st_save
        use_torch = True
    except ImportError:
        import numpy as np
        from safetensors.numpy import load_file as st_load, save_file as st_save
        use_torch = False

    folded: list[str] = []
    max_rel_delta = 0.0
    st_files = sorted(glob.glob(os.path.join(out, "*.safetensors")))
    for shard in st_files:
        hdr = _read_safetensors_header(shard)
        hits = [nm for nm in hdr if nm in target_map]
        if not hits:
            continue
        tensors = st_load(shard)
        changed = False
        for nm in hits:
            L, w = target_map[nm]
            r_row = R_np[L] if R_np.ndim == 3 else R_np
            t = tensors[nm]
            if use_torch:
                R_t = torch.from_numpy(r_row).float()
                f = ablit._fold_tensor(t, R_t, w, hidden)
                if f is None:
                    continue
                denom = float(t.float().abs().max()) or 1.0
                max_rel_delta = max(max_rel_delta, float((f.float() - t.float()).abs().max()) / denom)
                tensors[nm] = f
            else:
                if t.ndim not in (1, 2, 3) or not np.issubdtype(t.dtype, np.floating):
                    continue
                tf = t.astype(np.float32)
                if t.ndim == 1 and t.shape[0] == hidden:
                    fn = tf - w * ((tf @ r_row.T) @ r_row)
                elif t.shape[-2] == hidden:
                    fn = tf - w * (r_row.T @ (r_row @ tf))
                elif t.shape[-1] == hidden:
                    fn = tf - w * ((tf @ r_row.T) @ r_row)
                else:
                    continue
                denom = float(np.abs(tf).max()) or 1.0
                max_rel_delta = max(max_rel_delta, float(np.abs(fn - tf).max()) / denom)
                tensors[nm] = fn.astype(t.dtype)
            folded.append(nm)
            changed = True
        if changed:
            tmp = shard + ".tmp"
            st_save(tensors, tmp)
            os.replace(tmp, shard)

    if not folded:   # a fold that touched nothing would ship an un-decensored pack labelled "fold"
        raise ValueError("fold matched 0 writer tensors in %s (graph writer names %s ...): the spec was made for another layout" % (out, sorted(target_map)[:2]))
    return {
        "mode": "fold",
        "folded_tensors": sorted(folded),
        "n_folded": len(folded),
        "max_rel_delta": round(max_rel_delta, 6),
        "spec_signature": ablit.signature(ablit_spec),
    }


def _stage_decensor(out: str, mode: str, ablit_spec: str | None, dry_run: bool) -> dict[str, Any]:
    if mode == "none":
        return {"mode": "none"}
    if not ablit_spec or not os.path.isfile(ablit_spec):
        raise ValueError(f"--decensor {mode} requires an existing --ablit-spec PATH")
    from kyojin_core import ablit
    sp, R = ablit.read_spec_np(ablit_spec)
    sig = ablit.signature(ablit_spec)
    if dry_run:
        return {"mode": mode, "dry_run": True, "spec": ablit_spec, "signature": sig, "r_shape": list(R.shape)}

    if mode == "sidecar":
        dec_dir = os.path.join(out, "decensor")
        os.makedirs(dec_dir, exist_ok=True)
        shutil.copy2(ablit_spec, os.path.join(dec_dir, "ablit.json"))
        tpath = ablit._tensor_path(ablit_spec, sp)
        shutil.copy2(tpath, os.path.join(dec_dir, "ablit.json.safetensors"))
        return {
            "mode": "sidecar",
            "path": "decensor/ablit.json",
            "signature": sig,
            "n_layers": int(sp["n_layers"]),
            "hidden": int(R.shape[-1]),
            "r_shape": list(R.shape),
        }

    if mode == "fold":
        return _fold_safetensors_dir(out, ablit_spec)

    raise ValueError(f"unknown decensor mode: {mode!r}")


def _stage_gate(out: str, gate_off: str | None, gate_on: str | None,
                gate_url: str | None, gate_n: int, gate_seed: int,
                max_drop: float, alpha: float, dry_run: bool) -> dict[str, Any]:
    if dry_run:
        return {"status": "DRY_RUN"}
    if gate_off and gate_on:
        cmd = [
            sys.executable, os.path.join(TOOLS, "approx_eval.py"), "compare",
            gate_off, gate_on, "--max-drop", str(max_drop), "--alpha", str(alpha),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        passed = p.returncode == 0
        return {
            "status": "PASS" if passed else "FAIL",
            "returncode": p.returncode,
            "off": os.path.abspath(gate_off),
            "on": os.path.abspath(gate_on),
            "max_drop": max_drop,
            "alpha": alpha,
            "report": (p.stdout + p.stderr).strip(),
        }
    if gate_url:
        on_path = os.path.join(out, ".stages", "gate_on.json")
        cmd = [
            sys.executable, os.path.join(TOOLS, "approx_eval.py"), "run",
            "--base-url", gate_url, "--n", str(gate_n), "--seed", str(gate_seed), "--out", on_path,
        ]
        subprocess.run(cmd, check=True)
        data = json.load(open(on_path))
        rows = data.get("rows") or data.get("results") or []
        n_ok = sum(1 for r in rows if r.get("correct"))
        acc = (n_ok / len(rows)) if rows else 0.0
        return {
            "status": "MEASURED_SINGLE_ARM",
            "base_url": gate_url,
            "n": len(rows),
            "correct": n_ok,
            "accuracy": round(acc, 4),
            "out": on_path,
        }
    return {"status": "PENDING_SERVED_GATE"}


def verify_pack(out: str) -> dict[str, Any]:
    mp = os.path.join(out, "kyojin_pack.json")
    if not os.path.isfile(mp):
        return {"ok": False, "errors": [f"missing {mp}"]}
    m = json.load(open(mp))
    errors: list[str] = []
    if m.get("manifest_version") != MANIFEST_VERSION:
        errors.append(f"bad manifest_version: {m.get('manifest_version')!r}")
    dec = m.get("decensor") or {}
    if dec.get("mode") == "sidecar":
        ap = os.path.join(out, dec.get("path", "decensor/ablit.json"))
        if not os.path.isfile(ap):
            errors.append(f"missing decensor sidecar {ap}")
        else:
            from kyojin_core import ablit
            if ablit.signature(ap) != dec.get("signature"):
                errors.append("decensor sidecar signature mismatch")
    gate = m.get("gate") or {}
    if gate.get("status") == "FAIL":
        errors.append("approx_eval gate FAILED")
    return {"ok": not errors, "errors": errors, "gate": gate.get("status"), "decensor": dec.get("mode")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="detect model family, format, byte breakdown, and per-host fit")
    p_ins.add_argument("src")
    p_ins.add_argument("--target", choices=("mac", "strix", "rtx", "all"), default="all")

    p_run = sub.add_parser("run", help="run unified conversion + optional decensoring + quality gate")
    p_run.add_argument("src")
    p_run.add_argument("out")
    p_run.add_argument("--target", choices=("mac", "strix", "rtx"), default="mac")
    p_run.add_argument("--format", choices=("auto", "native", "exl3", "bf16"), default="auto")
    p_run.add_argument("--preset", choices=("small", "balanced", "high"), default="balanced")
    p_run.add_argument("--bits", default="")
    p_run.add_argument("--plan", default=None)
    p_run.add_argument("--cal", default=None)
    p_run.add_argument("--cal-random", default=None, metavar="ROWS,COLS")
    p_run.add_argument("--decensor", choices=("none", "sidecar", "fold"), default="none")
    p_run.add_argument("--ablit-spec", default=None)
    p_run.add_argument("--gate-off", default=None)
    p_run.add_argument("--gate-on", default=None)
    p_run.add_argument("--gate-url", default=None)
    p_run.add_argument("--gate-n", type=int, default=100)
    p_run.add_argument("--gate-seed", type=int, default=42)
    p_run.add_argument("--max-drop", type=float, default=0.02)
    p_run.add_argument("--alpha", type=float, default=0.05)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--resume", action="store_true")

    p_ver = sub.add_parser("verify", help="verify kyojin_pack.json manifest, sidecar signature, and gate verdict")
    p_ver.add_argument("out")

    a = ap.parse_args(argv)
    if a.cmd == "inspect":
        print(json.dumps(inspect_model(a.src, a.target), indent=2))
        return 0
    if a.cmd == "verify":
        res = verify_pack(a.out)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 2

    # cmd == "run"
    t0 = time.time()
    info = _stage_done(a.out, "inspect", a.resume) or inspect_model(a.src, a.target)
    if not a.dry_run:
        _write_stage(a.out, "inspect", info)

    conv = _stage_done(a.out, "convert", a.resume) or _stage_convert(
        a.src, a.out, info, a.target, a.format, a.preset, a.bits, a.plan, a.cal,
        copy_weights=(a.decensor == "fold"), dry_run=a.dry_run, cal_random=a.cal_random,
    )
    if not a.dry_run:
        _write_stage(a.out, "convert", conv)

    dec = _stage_done(a.out, "decensor", a.resume) or _stage_decensor(
        a.out, a.decensor, a.ablit_spec, dry_run=a.dry_run,
    )
    if not a.dry_run:
        _write_stage(a.out, "decensor", dec)

    gate = _stage_gate(
        a.out, a.gate_off, a.gate_on, a.gate_url, a.gate_n, a.gate_seed,
        a.max_drop, a.alpha, dry_run=a.dry_run,
    )
    if not a.dry_run:
        _write_stage(a.out, "gate", gate)

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 3),
        "target": a.target,
        "inspect": info,
        "convert": conv,
        "decensor": dec,
        "gate": gate,
    }
    if not a.dry_run:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "kyojin_pack.json"), "w") as f:
            json.dump(manifest, f, indent=2)
    print(json.dumps(manifest, indent=2))
    return 2 if gate.get("status") == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
