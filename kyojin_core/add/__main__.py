"""python -m kyojin_core.add <repo> --out DIR [--profile quick|full] [--rivals rivals.json] ..."""
import argparse
import json
import os
import sys

from .catalog import Catalog
from .errors import AddError
from .pipeline import run_add


def _loadable(repo, revision):
    """the answer of the file headers, before a long download; a repo they cannot answer for goes on"""
    from . import precheck
    try:
        r = precheck.check_repo(repo, revision=revision)
    except AddError as e:
        print(f"not checked before the download: {e}", file=sys.stderr)
        return True
    print(precheck.text(r), file=sys.stderr)
    return r["ok"]


def main(argv=None, catalog=None):
    ap = argparse.ArgumentParser(prog="kyojin add")
    ap.add_argument("repo", help="Hugging Face repo id or local directory (safetensors or GGUF)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default="quick", choices=["quick", "full"])
    ap.add_argument("--long-max", type=int)
    ap.add_argument("--rivals", help="JSON {name: decode tok/s}")
    ap.add_argument("--revision")
    ap.add_argument("--dest")
    ap.add_argument("--reference", default="auto", choices=["auto", "transformers", "llamacpp"])
    ap.add_argument("--backend", default="cuda", choices=["cuda", "rocm", "torch_ref"], help="engine under test (kernels of this device)")
    ap.add_argument("--device", default="cuda", help="torch device of the engine under test (cuda, cuda:0, cpu)")
    ap.add_argument("--oracle", default="torch_ref", choices=["torch_ref", "external"],
                    help="torch_ref = the spec v2 oracle through the same graph (default); external = transformers / llama.cpp (--reference)")
    ap.add_argument("--oracle-device", default="cpu")
    ap.add_argument("--port", type=int, default=0, help="lane port for FULL CHECK (0 = free loopback port; never a family port)")
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--no-check", action="store_true", help="download even if the file headers say the engine cannot load the model")
    ap.add_argument("--no-wire", action="store_true", help="legacy: empty catalog, no hooks")
    a = ap.parse_args(argv)
    rivals = json.load(open(a.rivals)) if a.rivals else None
    kw = {}
    if a.no_wire:
        cat = catalog or Catalog()
    else:
        from . import wire
        if not (a.no_check or catalog or os.path.exists(a.repo)) and not _loadable(a.repo, a.revision):
            return 1
        cat = catalog or wire.WiredCatalog(device=a.backend)
        kw = wire.make_hooks(device=a.device, backend=a.backend, ref_backend="torch_ref", ref_device=a.oracle_device, serve_port=a.port, ctx=a.ctx)
        if a.oracle == "external":
            kw.pop("reference_factory")
    rep = run_add(a.repo, a.out, cat, profile=a.profile, long_max=a.long_max, rivals=rivals,
                  revision=a.revision, dest=a.dest, ref_kind=a.reference, **kw)
    print(rep.to_markdown())
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
