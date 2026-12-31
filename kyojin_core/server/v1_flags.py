# SPDX-License-Identifier: MIT
"""V1 command-line compatibility (F7): every flag of the published V1 servers (tools/*/serve.py, the Mac server) is accepted by
`python -m kyojin_core.server` and either maps to its V2 knob or stops the server with a message naming the V2 way. Never silently ignored.

Kinds (ROWS):
  alias   the same knob under its V2 name (--sessions -> --slots); an explicit V2 flag wins over its V1 alias
  env     the V2 environment knob the engines read (--num-draft N -> KYOJIN_SPEC_DEPTH=N); the flag wins over the environment
  accept  what V2 already does by default, what V2 does not have turned off, or a size V2 picks itself: one notice line, no exit
  refuse  ignoring it would change the output or break what was asked: the server stops before loading the pack, naming the V2 way
  (plus value mappers: bits, kvmode, tq, thinking, depth, policy, ngram, ced, feature_env, print)
Device facts (which engine has CED prefill, the draft confidence cut, the TurboQuant KV pool) come from backends/registry.ENGINE_FEATURES.
add_args() registers them in their own help group; apply(a) runs right after parse_args and returns the notice lines (or raises SystemExit)."""
from __future__ import annotations

from kyojin_core.engine import kv_disk as _kv_disk

SPEC = "V2 binds the pack's own drafter (spec/binder.py: MTP / DSpark / n-gram lookup); KYOJIN_SPEC_HEAD=<kind> forces one, --num-draft N caps the depth, --num-draft 0 turns speculation off"
POLICY = "V2 picks the draft depth per request from measured costs (spec/policy.py); --num-draft N caps it, KYOJIN_SPEC_POLICY=0 fixes it"
KVFMT = "V2 sets the KV cache format with --k-bits / --v-bits (KYOJIN_KV_BITS, CUDA / ROCm; KYOJIN_KVWIN=sink:window adds an fp16 sink + window) or KYOJIN_TQ=kbits:vbits:sink:window (TurboQuant, every GPU engine)"
PREFIX = "V2 sizes its prefix cache itself (KYOJIN_PC_KEEP snapshots per slot on torch); the memory budget is KYOJIN_MEM_BUDGET_GIB"
NUM = {"--kv-disk-gib": float, "--kv-disk-block": int}
_KVD = _kv_disk.defaults_note()                                         # the per-engine disk tier defaults, from their tables
SCHED = "V2 interleaves prefill and decode itself (KYOJIN_PREFILL_BUDGET = prefill rows per tick)"
KV_MODES = "default, fp16, q8 / q6 / q5 / q4 (KV bits), quant (with --cache-bits N), tq (KYOJIN_TQ: MLX, CUDA, ROCm)"

# Rule: REFUSE only when ignoring the flag would change the output or break what the user explicitly asked for; MAP when a V2 knob does the
# same thing; ACCEPT with one notice line when the flag turns on what V2 does by default, turns off what V2 does not have, or only tunes a size.
# flag: (kind, value?, target, note). value: True = the flag takes a value, False = a switch.
ROWS = {
    "--sessions": ("alias", True, "slots", int),
    "--max-batch": ("alias", True, "slots", int),
    "--max-ctx": ("alias", True, "ctx", int),
    "--family": ("alias", True, "arch", str),
    "--reasoning-effort": ("alias", True, "default_reasoning_effort", str),
    "--default-max-new": ("alias", True, "default_max_tokens", int),
    "--cache-bits": ("bits", True, None, "KV bits for keys and values (0 = fp16): --k-bits N --v-bits N"),
    "--kv": ("bits", True, None, "'16' or 'K,V': --k-bits K --v-bits V"),
    "--kv-mode": ("kvmode", True, None, f"KV cache format: {KV_MODES}"),
    "--tq-sink": ("tq", True, None, "--kv-mode tq: first tokens kept fp16 (the sink field of KYOJIN_TQ)"),
    "--tq-window": ("tq", True, None, "--kv-mode tq: last tokens kept fp16 (the window field of KYOJIN_TQ)"),
    "--thinking": ("thinking", True, None, "on / off: off = --no-thinking"),
    "--default-thinking": ("thinking", True, None, "on / off: off = --no-thinking"),
    "--num-draft": ("depth", True, None, "speculative depth cap: KYOJIN_SPEC_DEPTH=N, 0 = KYOJIN_SPEC=0"),
    "--mtp-depth": ("depth", True, None, "speculative depth cap: KYOJIN_SPEC_DEPTH=N, 0 = KYOJIN_SPEC=0"),
    "--no-dynamic-draft": ("env", False, (("KYOJIN_SPEC_POLICY", "0"),), "fixed draft depth (the --num-draft depth)"),
    "--draft-policy": ("policy", True, None, "mix = MTP + n-gram lookup (KYOJIN_SPEC_LOOKUP=1), mtp = the MTP chain (KYOJIN_SPEC_LOOKUP=0)"),
    "--ngram": ("ngram", True, None, "n-gram lookup drafting, min match length: KYOJIN_SPEC_LOOKUP=1 KYOJIN_SPEC_LOOKUP_MIN_MATCH=N (0 = off)"),
    "--draft-conf": ("feature_env", True, ("draft_conf", "KYOJIN_DSPARK_CONF"), "DSpark confidence cut of the draft head"),
    "--draft-confidence": ("feature_env", True, ("draft_conf", "KYOJIN_DSPARK_CONF"), "DSpark confidence cut of the draft head"),
    "--ced": ("ced", False, "1", "CED prefill on (KYOJIN_CED=1)"),
    "--no-ced": ("ced", False, "0", "CED prefill off (KYOJIN_CED=0, the V2 default)"),
    "--ced-tail": ("feature_env", True, ("ced_prefill", "KYOJIN_CED_TAIL"), "rows of the decoder half per CED chunk"),
    "--prefill-chunk": ("env", True, ("KYOJIN_PREFILL_CHUNK", "KYOJIN_MLX_CHUNK"), "prefill rows per forward"),
    "--max-chunk": ("env", True, ("KYOJIN_PREFILL_CHUNK", "KYOJIN_MLX_CHUNK"), "prefill rows per forward"),
    "--cache-limit-mb": ("mb", True, "KYOJIN_MLX_CACHE_GB", "allocator buffer-cache bound"),
    "--tokenizer": ("env", True, ("KYOJIN_TOKENIZER_DIR",), "tokenizer.json directory"),
    "--admin-knobs": ("env", False, ("KYOJIN_ADMIN_FLAGS",), "the loopback admin endpoint (/admin/flags in V2)"),
    "--exact-prefix-cache": ("accept", False, None, "exact prefix reuse is the V2 behaviour"),
    "--print-config": ("print", False, None, "print the effective setup (V2 flags + KYOJIN_* environment) and go on"),
    "--no-uncensor": ("accept", False, None, "V2 never arms a refusal-direction preset unless asked (--ablation, off by default)"),
    "--no-kv-disk": ("env", False, ("KYOJIN_KV_DISK_OFF",), "the disk KV tier off (an explicit --kv-disk DIR keeps it on, V1)"),
    "--no-dflash": ("env", False, ("KYOJIN_NO_DFLASH",), "no external block drafter: none named (--dflash-dir, --draft-pack), declared by the pack, or found in <pack>/drafter or beside it. A head in the model's own weights still drafts (--num-draft 0: plain decode)"),
    "--spec-gate": ("accept", False, None, POLICY),
    "--no-spec-gate": ("env", False, (("KYOJIN_SPEC_GATE", "0"),), "always draft: no cold-start gate (first-draft confidence), no break-even cooldown, no measured-rate off switch (depth still follows the policy)"),
    "--spec-gate-reset-per-request": ("accept", False, None, POLICY),
    "--draft-auto": ("accept", False, None, POLICY),
    "--dynamic-draft": ("accept", False, None, POLICY),
    "--dflash-adapt": ("onoff", True, ("KYOJIN_SPEC_POLICY",), "measured per-request depth (spec/policy.py): on = KYOJIN_SPEC_POLICY=1 (V2 default), off = fixed depth"),
    "--draft-cost": ("accept", True, None, POLICY),
    "--row-cost": ("accept", True, None, POLICY),
    "--row-budget": ("accept", True, None, POLICY),
    "--draft-fill-rows": ("accept", True, None, SPEC),
    "--ndt": ("depth", True, None, "max draft tokens per round: KYOJIN_SPEC_DEPTH=N, 0 = KYOJIN_SPEC=0"),
    "--ngram-ram": ("accept", False, None, "V2 has no streamed n-gram table (the lookup drafter keeps its table in RAM)"),
    "--max-history": ("accept", True, None, "V2 sizes the recurrent-state history from the draft depth (--num-draft)"),
    "--decode-per-chunk": ("accept", True, None, SCHED),
    "--sched-chunk": ("accept", True, None, SCHED),
    "--prefix-cache-mb": ("accept", True, None, PREFIX),
    "--prefix-block": ("accept", True, None, PREFIX),
    "--kv-budget": ("accept", True, None, PREFIX),
    "--slot-save-path": ("env", True, ("KYOJIN_SLOT_SAVE_PATH",), "directory of the llama.cpp /slots save / restore files (POST /slots/0?action=save|restore|erase)"),
    "--kv-disk": ("env", True, ("KYOJIN_KV_DISK",), "directory of the disk KV tier (engine/kv_disk.py; survives a restart; " + _KVD + ")"),
    "--kv-disk-gib": ("env", True, ("KYOJIN_KV_DISK_GIB",), "byte cap of the disk KV tier in GiB, least recently used first (" + _KVD + ")"),
    "--kv-disk-block": ("env", True, ("KYOJIN_KV_DISK_BLOCK",), "tokens a chain must grow before its disk checkpoint is written again (default 8192)"),
    "--kvwin": ("kvwin", True, None, KVFMT),
    "--dflash": ("accept", False, None, "the DFlash block drafter is on whenever --dflash-dir (KYOJIN_DRAFT_DIR) names a pack that binds"),
    "--dflash-dir": ("env", True, ("KYOJIN_DRAFT_DIR",), "external block drafter pack (spec/block_draft.py: DFlash / DFlash2 / speculators DSpark); a comma list tries each in turn"),
    "--draft-pack": ("env", True, ("KYOJIN_DRAFT_PACK",), "external DF2P .pack block drafter (spec/heads/df2p_head.py); generic by pack header and layer list, or declared by the model pack manifest"),
    "--drafter": ("refuse", True, None, SPEC),
    "--gguf-mtp": ("env", True, ("KYOJIN_MTP_DIR",), "directory of the side MTP tensors (mtp.* safetensors) overlaid on the body by open_weights; default: <pack>/mtp"),
    "--mtp-head": ("env", True, ("KYOJIN_MTP_DIR",), "directory of the side MTP tensors (mtp.* safetensors) overlaid on the body by open_weights; default: <pack>/mtp"),
    "--loader": ("refuse", True, None, "V2 loads every pack through one engine (--device picks the backend)"),
    "--engine-opt": ("refuse", True, None, "V2 engine options are KYOJIN_* environment knobs (see /admin/flags with KYOJIN_ADMIN_FLAGS=1)"),
}
REFUSED = frozenset(f for f, r in ROWS.items() if r[0] == "refuse")


def dest(flag: str) -> str:
    return "v1_" + flag[2:].replace("-", "_")


def add_args(ap) -> None:
    g = ap.add_argument_group("V1 compatibility", "flags of the V1 servers: each maps to its V2 knob, is accepted with a notice, or stops the server naming the V2 way")
    for flag, (kind, val, _, note) in ROWS.items():
        h = note if isinstance(note, str) else f"V1 name of --{ROWS[flag][2].replace('_', '-')}"
        if val:
            g.add_argument(flag, dest=dest(flag), default=None, metavar="V", help=h)
        else:
            g.add_argument(flag, dest=dest(flag), action="store_true", default=False, help=h)


def _bits(v: str) -> tuple:
    try:
        parts = [int(x) for x in str(v).split(",")]
    except ValueError:
        raise SystemExit(f"bad KV bits {v!r}: N or K,V") from None
    k, vb = (parts[0], parts[-1]) if len(parts) in (1, 2) else (None, None)
    if k is None:
        raise SystemExit(f"bad KV bits {v!r}: N or K,V")
    return (16 if k == 0 else k), (16 if vb == 0 else vb)


def _int(shown, v) -> int:
    try:
        return int(v)
    except ValueError:
        raise SystemExit(f"{shown}: expected an integer") from None


def apply(a, environ=None) -> list:
    """V1 flags of `a` -> V2 fields / environment; returns the notice lines. SystemExit on a refused flag or a bad value."""
    import os
    env = os.environ if environ is None else environ
    from kyojin_core.backends import registry
    device = a.device
    dev = f"--device {device if device is not None else '?'}"
    notes = []
    for flag, (kind, val, target, note) in ROWS.items():
        v = getattr(a, dest(flag), None)  # duck: argparse namespace of an older caller may lack the flag
        if v is None or v is False:
            continue
        shown = flag if v is True else f"{flag} {v}"
        if kind == "refuse":
            raise SystemExit(f"{shown}: not supported in V2. {note}")
        if kind == "alias":
            if getattr(a, target, None) in (None, 0):  # duck: argparse namespace of an older caller may lack the flag
                try:
                    setattr(a, target, note(v))
                except ValueError:
                    raise SystemExit(f"{shown}: expected {note.__name__}") from None
                notes.append(f"{shown} -> --{target.replace('_', '-')} (V2 name)")
        elif kind == "onoff":
            s = str(v).strip().lower()
            if s not in ("on", "off", "1", "0", "true", "false", "yes", "no"):
                raise SystemExit(f"{shown}: on or off")
            for e in target:
                env[e] = "1" if s in ("on", "1", "true", "yes") else "0"
            notes.append(f"{shown} -> {', '.join(f'{e}={env[e]}' for e in target)}")
        elif kind == "kvwin":
            if not registry.has(device, "kvwin"):
                raise SystemExit(f"{shown}: not supported in V2 on {str(device or '?').upper()} yet. {note}")
            from kyojin_core.kv import kvwin
            try:
                cfg = kvwin.parse_spec(v)
            except ValueError as e:
                raise SystemExit(f"{shown}: {e}") from None
            if cfg is not None:
                env["KYOJIN_KVWIN"] = f"{cfg.S}:{cfg.W}"
                notes.append(f"{shown} -> KYOJIN_KVWIN={cfg.S}:{cfg.W} (fp16 sink + window ring on the packed KV cache; needs --k-bits / --v-bits below 16)")
        elif kind == "accept":
            notes.append(f"{shown}: accepted, no effect in V2: {note}")
        elif kind == "env":
            if flag in NUM:
                try:
                    if NUM[flag](v) < 0:
                        raise ValueError
                except ValueError:
                    raise SystemExit(f"{shown}: expected a non-negative {NUM[flag].__name__}") from None
            if flag == "--no-kv-disk" and getattr(a, dest("--kv-disk"), None):  # duck: argparse namespace of an older caller may lack the flag
                notes.append(f"{shown}: ignored, an explicit --kv-disk DIR keeps the disk tier on (V1)")
                continue
            pairs = [(e if isinstance(e, tuple) else (e, "1" if v is True else str(v))) for e in target]
            for e, x in pairs:
                env[e] = x
            notes.append(f"{shown} -> {', '.join(f'{e}={x}' for e, x in pairs)}")
        elif kind == "mb":
            try:
                env[target] = repr(float(v) / 1024)
            except ValueError:
                raise SystemExit(f"{shown}: expected a number of MB") from None
            notes.append(f"{shown} -> {target}={env[target]}")
        elif kind == "bits":
            k, vb = _bits(v)
            if a.k_bits is None and a.v_bits is None:
                a.k_bits, a.v_bits = k, vb
                notes.append(f"{shown} -> --k-bits {k} --v-bits {vb}")
        elif kind == "thinking":
            s = str(v).strip().lower()
            if s in ("off", "0", "false", "no"):
                a.no_thinking = True
                notes.append(f"{shown} -> --no-thinking")
            elif s not in ("on", "1", "true", "yes"):
                raise SystemExit(f"{shown}: on or off")
        elif kind == "depth":
            n = _int(shown, v)
            if n < 0:
                raise SystemExit(f"{shown}: expected 0 (off) or a depth >= 1")
            if n == 0:
                env["KYOJIN_SPEC"] = "0"
                notes.append(f"{shown} -> KYOJIN_SPEC=0 (no speculation)")
            else:
                env["KYOJIN_SPEC_DEPTH"] = str(n)
                notes.append(f"{shown} -> KYOJIN_SPEC_DEPTH={n}")
        elif kind == "policy":
            s = str(v).strip().lower()
            if s == "mix":
                env["KYOJIN_SPEC_LOOKUP"] = "1"
            elif s == "mtp":
                env["KYOJIN_SPEC_LOOKUP"] = "0"
            elif s == "dflash":
                notes.append(f"{shown}: the external block drafter of --dflash-dir (KYOJIN_DRAFT_DIR)")
                continue
            else:
                raise SystemExit(f"{shown}: not supported in V2 (mix, mtp or dflash). {SPEC}")
            notes.append(f"{shown} -> KYOJIN_SPEC_LOOKUP={env['KYOJIN_SPEC_LOOKUP']}")
        elif kind == "ngram":
            n = _int(shown, v)
            if n < 0:
                raise SystemExit(f"{shown}: expected 0 (off) or a min match length >= 1")
            env["KYOJIN_SPEC_LOOKUP"] = "1" if n else "0"
            if n:
                env["KYOJIN_SPEC_LOOKUP_MIN_MATCH"] = str(n)
            notes.append(f"{shown} -> KYOJIN_SPEC_LOOKUP={env['KYOJIN_SPEC_LOOKUP']}" + (f", KYOJIN_SPEC_LOOKUP_MIN_MATCH={n}" if n else ""))
        elif kind == "feature_env":
            feat, knob = target
            if registry.has(device, feat):
                env[knob] = str(v)
                notes.append(f"{shown} -> {knob}={v}")
            else:
                notes.append(f"{shown}: accepted, no effect on {dev} ({note}: {knob}, --device {' / '.join(registry.devices_with(feat))} only)")
        elif kind == "ced":
            if registry.has(device, "ced_prefill"):
                env["KYOJIN_CED"] = target
                notes.append(f"{shown} -> KYOJIN_CED={target}")
            elif target == "1":
                on = " / ".join(registry.devices_with("ced_prefill"))
                raise SystemExit(f"{shown}: not supported on {dev}. CED prefill is an engine path of --device {on} in V2 (KYOJIN_CED=1 there)")
            else:
                notes.append(f"{shown}: accepted, no effect on {dev} (no CED prefill there)")
    if str(getattr(a, dest("--draft-policy"), None) or "").strip().lower() == "dflash" and not (env.get("KYOJIN_DRAFT_DIR") or env.get("KYOJIN_DRAFT_PACK")):  # duck: argparse namespace of an older caller may lack the flag
        raise SystemExit("--draft-policy dflash: needs the drafter pack, give --dflash-dir DIR (KYOJIN_DRAFT_DIR) or --draft-pack FILE (KYOJIN_DRAFT_PACK)")
    dropped = [k for k in ("KYOJIN_DRAFT_DIR", "KYOJIN_DRAFT_PACK") if getattr(a, dest("--no-dflash"), False) and env.pop(k, None)]  # duck: argparse namespace of an older caller may lack the flag
    if dropped:
        notes.append("--no-dflash: %s dropped, no external block drafter" % ", ".join(dropped))
    notes += _kv_mode(a, env, registry.has(device, "tq_kv"), dev)
    if getattr(a, dest("--print-config"), False):  # duck: argparse namespace of an older caller may lack the flag
        notes.append("effective setup: " + effective_setup(a, env))
    return notes


def _kv_mode(a, env, tq_kv, dev) -> list:
    """--kv-mode (+ --tq-sink / --tq-window): mapped values, the others refused naming the valid ones"""
    import re
    mode = getattr(a, dest("--kv-mode"), None)  # duck: argparse namespace of an older caller may lack the flag
    sink, win = getattr(a, dest("--tq-sink"), None), getattr(a, dest("--tq-window"), None)  # duck: argparse namespace of an older caller may lack the flag
    if mode is None:
        return [f"{f} {x}: accepted, no effect without --kv-mode tq" for f, x in (("--tq-sink", sink), ("--tq-window", win)) if x is not None]
    shown, m = f"--kv-mode {mode}", str(mode).strip().lower()
    explicit = a.k_bits is not None or a.v_bits is not None
    if m == "default":
        return [f"{shown}: accepted, the V2 default KV format"]
    if m == "fp16" or (q := re.fullmatch(r"q(\d+)", m)):
        bits = 16 if m == "fp16" else int(q.group(1))
        if bits not in (4, 5, 6, 8, 16):
            raise SystemExit(f"{shown}: not supported in V2; valid values: {KV_MODES}")
        if not explicit:
            a.k_bits = a.v_bits = bits
        return [f"{shown} -> --k-bits {a.k_bits} --v-bits {a.v_bits}"]
    if m == "quant":
        if not explicit:
            raise SystemExit(f"{shown}: give the bits (--cache-bits N or --k-bits / --v-bits); valid values: {KV_MODES}")
        return [f"{shown} -> --k-bits {a.k_bits} --v-bits {a.v_bits}"]
    if m == "tq":
        if not tq_kv:
            from kyojin_core.backends import registry
            on = " / ".join(registry.devices_with("tq_kv"))
            raise SystemExit(f"{shown}: not supported on {dev}: TurboQuant (KYOJIN_TQ) is a KV cache of --device {on} in V2; valid here: "
                             "default, fp16, q8 / q6 / q5 / q4, quant with --cache-bits N")
        k = a.k_bits if a.k_bits is not None else 6
        vb = a.v_bits if a.v_bits is not None else k
        a.k_bits = a.v_bits = None                                     # the bits belong to the TurboQuant pool, not KYOJIN_KV_BITS
        env["KYOJIN_TQ"] = f"{k}:{vb}:{_int('--tq-sink', sink) if sink is not None else 4}:{_int('--tq-window', win) if win is not None else 256}"
        return [f"{shown} -> KYOJIN_TQ={env['KYOJIN_TQ']}"]
    raise SystemExit(f"{shown}: not supported in V2; valid values: {KV_MODES}")


def effective_setup(a, env) -> str:
    """--print-config: the V2 arguments that are set + the KYOJIN_* environment, as one JSON line"""
    import json
    args = {k: v for k, v in sorted(vars(a).items()) if not k.startswith("v1_") and v not in (None, False) and k != "template_text"}
    knobs = {k: env[k] for k in sorted(env) if k.startswith("KYOJIN_")}
    return json.dumps({"args": args, "env": knobs}, default=str)
