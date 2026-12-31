# SPDX-License-Identifier: MIT
"""--ablation: the server switch of the optional refusal-direction preset (F15; V1 HY4_ABLIT_SPEC). Off by default.

    --ablation off          (default) nothing is loaded, nothing is patched: the served model is bit-identical to a server without the switch
    --ablation auto         the spec the pack ships (<pack>/decensor/ablit.json); refused when the pack has none
    --ablation SPEC.json    that spec (+ SPEC.json.safetensors), checked against the graph (layer count, hidden size, hook points)

No weight file is edited: at load, the projection y <- y - w R^T (R y) is folded into the dense float writer matrices (attention out, MLP / expert
down) in memory, and every site whose writer is quantised keeps the runtime hook (kyojin_core/ablit.py), installed on each session executor
(graph/sessions.SessionPool.patches). On MLX (quantised writers, V1 kyojin-mac parity) every site keeps the runtime projection: one Metal kernel per
site on the stepper's graph executor (the portable projection kernel, MlxEngine._arm_ablation), the same spec file and hook points as torch.
An armed server exports KYOJIN_ABLATION_SIG (the spec's content hash): the disk KV tier's namespace holds it, so a checkpoint written with another spec,
or with none, is never restored."""
from __future__ import annotations

import os

SIG_ENV = "KYOJIN_ABLATION_SIG"
OFF = ("off", "0", "false", "no", "none", "")


def add_args(ap) -> None:
    ap.add_argument("--ablation", default="off", metavar="off|auto|SPEC",
                    help="refusal-direction preset (off by default): auto = the pack's decensor/ablit.json, or a spec path; folded in memory, no weight edit")
    ap.set_defaults(ablation_path=None)                          # prepare_mlx sets it on the mlx path only


def setting(a) -> str | None:
    s = str(getattr(a, "ablation", "off") or "off").strip()      # duck: argparse namespace of an older caller may lack the flag
    return None if s.lower() in OFF else s


def spec_path(pack_dir: str, s: str) -> str:
    """the spec file of a switch value that is not off; SystemExit naming the problem"""
    if s.lower() == "auto":
        p = os.path.join(pack_dir or "", "decensor", "ablit.json")
        if not os.path.isfile(p):
            raise SystemExit(f"--ablation auto: this pack ships no refusal-direction spec ({p}); pass a spec path or drop the flag")
        return p
    if not os.path.isfile(s):
        raise SystemExit(f"--ablation {s}: no such spec file")
    return s


def backend_device(be) -> str:
    """the torch device of a loaded backend: `dev` (every torch backend: TorchRef, CudaBackend, ROCm). Never `be.device` first: on a
    kyojin_core.backend.Backend subclass (CudaBackend) it is the engine Device seam, a property that RAISES RuntimeError ('no device installed')
    until an engine installs one (RTX F15 run, 16:15)."""
    dev = be.dev
    if dev is not None:
        return str(dev)
    try:
        d = be.device
    except RuntimeError:                                               # the Device seam: no device installed yet, not a torch device anyway
        d = None
    return str(d) if isinstance(d, str) or type(d).__name__ == "device" else "cpu"


def apply(pk, a, pack_dir: str):
    """arm the preset on a loaded torch pack: pk.weights becomes the folded weights, pk.ablit_patches the runtime hooks; returns the report or
    None (switch off: pk untouched)"""
    s = setting(a)
    if s is None:
        return None
    path = spec_path(pack_dir, s)
    from kyojin_core import ablit
    device = backend_device(pk.backend)
    try:
        pk.weights, patches, rep = ablit.load_spec_fold(path, pk.graph, device, pk.weights)
    except (ValueError, KeyError) as e:
        raise SystemExit(f"--ablation {s}: the spec does not fit this model: {e}") from None
    _check_covered(s, patches, pk)
    pk.ablit_patches = patches
    sig = _export_signature(path)
    return {"spec": path, "signature": sig, **rep}


def _check_covered(s: str, patches: dict, pk) -> None:
    """a hook runs on a node of the graph the executor runs: a site whose node an IR pass fused away would be skipped without a word, and the
    preset applied in part. SystemExit instead. (The MLX engine takes its sites from that graph itself: ablit.load_patches.)"""
    from kyojin_core.graph.exec import ir_passes
    lost = set(patches) - {n.id for n in ir_passes(pk.graph, pk.backend).nodes} if patches else ()
    if lost:
        raise SystemExit(f"--ablation {s}: not supported on this model: {len(lost)} of its {len(patches)} hook sites are inside fused blocks and "
                         "would be skipped. Start the server without --ablation.")


def _export_signature(path: str) -> str:
    from kyojin_core import ablit
    sig = ablit.signature(path)
    os.environ[SIG_ENV] = sig
    return sig


def install(eng, pk) -> None:
    """the runtime hooks on every session executor of the engine's pool (the ones open now and the ones opened later)"""
    patches = pk.ablit_patches
    if patches:
        eng.pool.set_patches(patches)


def prepare_mlx(a, pack_dir: str) -> str | None:
    """--device mlx, before the engine (and its disk tier) opens: the spec path of the switch (None = off) and its signature exported"""
    s = setting(a)
    if s is None:
        os.environ.pop(SIG_ENV, None)
        return None
    path = spec_path(pack_dir, s)
    try:
        from kyojin_core import ablit
        ablit.read_spec_np(path)
    except Exception as e:                                             # noqa: BLE001
        raise SystemExit(f"--ablation {s}: unreadable spec: {type(e).__name__}: {e}") from None
    _export_signature(path)
    return path


def install_mlx(eng, path: str | None) -> None:
    """the spec on the MLX engine before start(): its loop arms it on the stepper it builds (MlxEngine._arm_ablation); a spec that does not fit the
    graph is a load error (eng.load_error), not a silent no-op"""
    if path:
        eng.ablation = path
