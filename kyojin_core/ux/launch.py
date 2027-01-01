# SPDX-License-Identifier: MIT
"""`kyojin launch`: detect hardware, pick a fitting catalog model, fetch it and serve."""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from . import servers
from .hardware import Hardware, detect_hardware
from .models import ModelSpec, UxError, find_model, load_catalog, misfit, select_model


@dataclass
class LaunchPlan:
    hardware: dict
    model_id: str | None
    model_name: str | None
    model_repo: str | None
    model_path: str
    model_present: bool
    needs_download: bool
    download_gb: float
    command: list[str]

    def as_dict(self) -> dict:
        return asdict(self)


def default_models_dir() -> Path:
    override = os.environ.get("KYOJIN_MODELS_DIR")
    return Path(override).expanduser() if override else Path.home() / ".kyojin" / "models"


def has_model_files(path: Path) -> bool:
    if path.is_file():
        return path.suffix.lower() in (".gguf", ".safetensors")
    if not path.is_dir():
        return False
    if (path / "config.json").is_file():
        return True
    return any(child.suffix.lower() in (".gguf", ".safetensors") for child in path.iterdir() if child.is_file())


_MARK = ".kyojin-download.json"


def _sources(model: ModelSpec) -> list[dict]:
    return [{"repo": s.repo, "revision": s.revision, "files": list(s.files), "dir": s.dir} for s in model.sources]


def is_complete(model: ModelSpec, dest: Path) -> bool:
    """True when every source of this catalog entry was fetched to the end (an interrupted download leaves files but no mark)."""
    try:
        return json.loads((dest / _MARK).read_text(encoding="utf-8")) == _sources(model)
    except (OSError, ValueError):
        return False


def _check_disk(model: ModelSpec, dest: Path) -> None:
    have = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    need, free = model.size_gb * 1e9 - have, shutil.disk_usage(dest).free
    if need > free:
        raise UxError(f"{model.name} needs {need / 1e9:.0f} GB more on disk and {dest} has {free / 1e9:.0f} GB free; "
                      "use --models-dir DIR or a smaller --model-id (see --list-models)")


REVISION_ENV = "KYOJIN_MODEL_REVISION"      # (1.x, @twstagg) another branch, tag or commit of the model's repository than the catalog's


def asked_revision(model: ModelSpec) -> str:
    """the revision KYOJIN_MODEL_REVISION asks for; "" when unset or the one the catalog pins"""
    rev = os.environ.get(REVISION_ENV, "").strip()
    return "" if rev == model.revision else rev


def download_model(model: ModelSpec, dest: Path, downloader=None, must_hold_model: bool = False) -> Path:
    """Fetch a catalog model through Hugging Face Hub (lazy optional import)."""
    if downloader is None:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise UxError(
                "huggingface_hub is required to download a catalog model: "
                "pip install 'kyojin-core[add]' (or pass --model PATH)"
            ) from exc
        downloader = snapshot_download
    dest.mkdir(parents=True, exist_ok=True)
    _check_disk(model, dest)
    try:
        for s in model.sources:
            only = {"allow_patterns": list(s.files)} if s.files else {}
            downloader(s.repo, revision=s.revision, local_dir=str(dest / s.dir), **only)
    except Exception as exc:  # network, auth, missing repo
        raise UxError(f"download of {model.repo!r} failed: {exc}") from exc
    if must_hold_model and not has_model_files(dest):     # a revision with none of the wanted files downloads "fine": nothing is marked
        raise UxError(f"revision {model.revision!r} of {model.repo!r} holds no model files; check {REVISION_ENV}")
    (dest / _MARK).write_text(json.dumps(_sources(model)), encoding="utf-8")
    return dest


def build_command(model_path: Path | str, hw: Hardware, *, device: str | None = None,
                  host: str = "127.0.0.1", port: int = 8080, ctx: int = 0,
                  slots: int | None = None, served_id: str | None = None,
                  drafter: Path | None = None, server_args: tuple = ()) -> list[str]:
    """the server's command line; server_args = the options launch does not know, passed on as typed"""
    cmd = [
        sys.executable, "-P", "-m", "kyojin_core.server",      # -P: the installed engine, also when started from a clone of the repository
        "--model", str(model_path),
        "--device", device or hw.backend,
        "--host", host,
        "--port", str(port),
    ]
    if ctx:
        cmd += ["-c", str(ctx)]
    if slots is not None:
        cmd += ["--slots", str(slots)]
    if served_id:
        cmd += ["--model-id", served_id]
    if drafter:
        cmd += ["--dflash-dir", str(drafter)]
    return [*cmd, *server_args]


_SAME_AS = dict(rocm="cuda")     # --device names the catalog counts as another backend


def _check_fit(model: ModelSpec, hw: Hardware, device: str | None) -> None:
    """Refuse a download this machine cannot serve. A pack already on the disk is never refused (--model PATH is the way to insist)."""
    if device:                                          # an explicit --device names the backend
        kind = device.split(":")[0]
        if kind == "cpu":                               # no memory rule to apply: slow, and the user asked for it
            return
        hw = replace(hw, backend=_SAME_AS.get(kind, kind))
    why = misfit(hw, model)
    if why:
        raise UxError(f"{model.name} does not fit: it {why}. Nothing was downloaded ({model.size_gb:.0f} GB). Run `kyojin launch` without --model-id "
                      "to get a model that fits, or download the pack yourself and start it with --model PATH")


def make_plan(args, hw: Hardware | None = None, catalog: list[ModelSpec] | None = None,
              models_dir: Path | None = None) -> LaunchPlan:
    hw = hw or detect_hardware()
    models = catalog if catalog is not None else load_catalog()
    drafter, size = None, 0.0
    if args.model:
        local = Path(args.model).expanduser()
        if not args.dry_run and not local.exists():
            raise UxError(f"local model path does not exist: {local}")
        model_id, model_name, model_repo, path = None, local.name or str(local), None, local
        present = local.exists()
    else:
        model = (find_model(args.model_id, models) if args.model_id else select_model(hw, models)).on(hw)
        requested_dir = getattr(args, "models_dir", None)
        root = models_dir if models_dir is not None else (Path(requested_dir).expanduser() if requested_dir else default_models_dir())
        path = root / model.id
        model_id, model_name, model_repo = model.id, model.name, model.repo
        if rev := asked_revision(model):                  # its own folder: the pack of one revision is never served as another's
            model = replace(model, revision=rev)
            path = root / f"{model.id}@{re.sub(r'[^A-Za-z0-9._-]', '-', rev)}"
            model_repo = f"{model.repo}@{rev}"
        present = is_complete(model, path) or (args.no_download and has_model_files(path))
        if not present:
            _check_fit(model, hw, args.device)
        size = model.size_gb
        if model.drafter:
            drafter = path / model.drafter
    return LaunchPlan(
        hardware=hw.as_dict(),
        model_id=model_id,
        model_name=model_name,
        model_repo=model_repo,
        model_path=str(path),
        model_present=present,
        needs_download=model_id is not None and not present,
        download_gb=size,
        command=build_command(path, hw, device=args.device, host=args.host, port=args.port,
                              ctx=args.ctx, slots=args.slots, served_id=args.served_id, drafter=drafter,
                              server_args=tuple(getattr(args, "server_args", ()))),
    )


def _print_catalog(models: list[ModelSpec]) -> None:
    print(f"{'id':28s} {'model':24s} {'backends':16s} {'RAM':>6s} {'VRAM':>6s} {'download':>9s}")
    for m in sorted(models, key=lambda x: (-x.rank, x.id)):
        print(f"{m.id:28s} {m.name:24s} {','.join(m.backends):16s} {m.min_ram_gb:5.0f}G {m.min_vram_gb:5.0f}G {m.size_gb:7.0f}GB")


def become(cmd: list) -> None:
    """The launcher turns into the server (same process): Ctrl-C, SIGTERM and the exit status are the server's own. As a parent, subprocess.run
    killed the server 0.25 s after Ctrl-C: replies cut, saved prompts not written (server/graceful.py)."""
    sys.stdout.flush()
    sys.stderr.flush()
    os.execvp(cmd[0], cmd)


def launch_main(args, *, hw: Hardware | None = None, catalog: list[ModelSpec] | None = None,
                runner=None, downloader=None) -> int:
    if getattr(args, "list_models", False):
        _print_catalog(catalog if catalog is not None else load_catalog())
        return 0
    try:
        hw = hw or detect_hardware()
        plan = make_plan(args, hw, catalog)
        if "kyojin_core.server" in plan.command:
            from ..server.__main__ import build_parser as build_server_parser
            server_argv = plan.command[plan.command.index("kyojin_core.server") + 1:]
            build_server_parser().parse_args(server_argv)
        if runner is None and not args.dry_run:
            from ..server.http import listen_error
            if (err := listen_error(args.host, args.port)):
                raise UxError(err)
        if plan.needs_download and not args.dry_run:
            if args.no_download:
                raise UxError(f"model not present at {plan.model_path}; remove --no-download or pass --model PATH")
            model = find_model(plan.model_id, catalog if catalog is not None else load_catalog()).on(hw)
            if rev := asked_revision(model):
                model = replace(model, revision=rev)
            print(f"downloading {model.name}, {model.size_gb:.0f} GB -> {plan.model_path} (Ctrl-C stops it, the next launch goes on from there)", flush=True)
            download_model(model, Path(plan.model_path), downloader=downloader, must_hold_model=bool(rev))
            plan.model_present = True
            plan.needs_download = False
    except KeyboardInterrupt:
        return 130
    except UxError as exc:
        print(f"kyojin launch: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(plan.as_dict(), indent=2))
    else:
        m = plan.hardware
        print(f"hardware: {m['accelerator']} ({m['system']} {m['machine']})  "
              f"RAM {m['ram_gb']:.1f} GB  VRAM {m['vram_gb']:.1f} GB  backend {m['backend']}")
        if plan.model_name:
            quant = ""
            if plan.model_id:
                try:
                    quant = "  " + find_model(plan.model_id, catalog if catalog is not None else load_catalog()).quant
                except UxError:
                    pass
            print(f"model: {plan.model_name}{quant}  ({plan.model_repo or plan.model_path})")
        state = "present" if plan.model_present else (f"will download {plan.download_gb:.0f} GB" if args.dry_run else "download")
        print(f"path: {plan.model_path}  [{state}]")
        print("command: " + " ".join(shlex.quote(x) for x in plan.command), flush=True)
    if args.dry_run:
        return 0

    if runner is None:
        runner = become if os.name == "posix" else subprocess.run
        servers.record(args.host, args.port)              # for `kyojin connect`
    try:
        result = runner(plan.command)
        if hasattr(result, "returncode"):
            return int(result.returncode or 0)
        return int(result or 0)
    except KeyboardInterrupt:
        return 130
    except OSError as exc:
        print(f"kyojin launch: cannot start server: {exc}", file=sys.stderr)
        return 1


def add_parser(sub) -> argparse.ArgumentParser:
    p = sub.add_parser("launch", help="detect hardware, choose/download a fitting model and start the server", allow_abbrev=False,
                       epilog="Any other option goes to the server as typed (python -m kyojin_core.server --help). KYOJIN_MODEL_REVISION=REV "
                              "downloads that branch, tag or commit of the chosen model's repository instead of the catalog's.")
    p.add_argument("--model", help="local pack file or directory (skips hardware model selection)")
    p.add_argument("--model-id", help="catalog model id (default: best fitting model); one that does not fit this machine is refused before the download")
    p.add_argument("--models-dir", help="directory for downloaded catalog packs (default: ~/.kyojin/models)")
    p.add_argument("--device", help="override detected server --device")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("-c", "--ctx", type=int, default=0, help="context tokens per request (default: planned for 65536, one conversation may grow to the model's maximum, at most 524288, when the memory holds it)")
    p.add_argument("--slots", type=int)
    p.add_argument("--served-id", help="served model id (server --model-id)")
    p.add_argument("--no-download", action="store_true", help="fail instead of downloading a missing catalog model")
    p.add_argument("--dry-run", action="store_true", help="print detection, selection and server command only")
    p.add_argument("--json", action="store_true", help="print the launch plan as JSON")
    p.add_argument("--list-models", action="store_true", help="list the bundled catalog and exit")
    return p
