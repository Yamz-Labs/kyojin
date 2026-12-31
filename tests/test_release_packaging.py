"""Release packaging claims, checked mechanically: every file / flag / env var / extra / entrypoint the README names exists."""
import importlib
import os
import re
import subprocess
import sys
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
README = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
PYP = tomllib.load(open(os.path.join(ROOT, "pyproject.toml"), "rb"))


def _help():
    return subprocess.run([sys.executable, "-m", "kyojin_core.server", "--help"], capture_output=True, text=True, cwd=ROOT, timeout=120).stdout


def _cli_help():
    """the `kyojin <command>` parsers (connect, launch, top): README flags that belong to them are documented there, not on the server"""
    return "".join(subprocess.run([sys.executable, "-m", "kyojin_core", c, "--help"], capture_output=True, text=True, cwd=ROOT, timeout=120).stdout
                   for c in ("connect", "launch", "top"))


def _code_blob():
    out = []
    for dp, dns, fns in os.walk(os.path.join(ROOT, "kyojin_core")):
        dns[:] = [d for d in dns if d != "__pycache__"]
        out += [open(os.path.join(dp, f), errors="ignore").read() for f in fns if f.endswith((".py", ".cu", ".hip", ".cpp", ".json"))]
    return "\n".join(out)


def test_readme_local_links_and_paths_exist():
    paths = set(re.findall(r"\]\(((?:docs|docker|packaging|tools)/[^)#\s]+)", README))
    paths |= set(re.findall(r"`((?:docs|docker|packaging|tools)/[A-Za-z0-9_./-]+\.(?:md|py|yaml|service|sh|json))`", README))
    missing = sorted(p for p in paths if not os.path.exists(os.path.join(ROOT, p)))
    assert not missing, missing


def test_readme_cli_flags_are_in_server_help():
    h = _help()
    assert "--model" in h, h[-400:]
    h += _cli_help()
    flags = set(re.findall(r"(?<![\w-])(--[a-z][a-z0-9-]+)", " ".join(re.findall(r"`([^`]*server[^`]*)`", README))))
    flags |= set(re.findall(r"`(--[a-z][a-z0-9-]+)", README))
    flags -= {"--build-arg", "--gpus", "--group-add", "--device"} - set(re.findall(r"(--device)", h))      # docker's own flags (docker run / build)
    missing = sorted(f for f in flags if f not in h)
    assert not missing, missing


def test_readme_env_vars_exist_in_code():
    blob = _code_blob()
    names = set(re.findall(r"\b(KYOJIN_[A-Z0-9_]+)\b", README))
    missing = sorted(n for n in names if n not in blob)
    assert not missing, missing


def test_install_extras_named_in_readme_exist():
    extras = set(PYP["project"]["optional-dependencies"])
    named = set()
    for m in re.findall(r"kyojin-core\[([a-z,]+)\]|-e \"\.\[([a-z,]+)\]\"", README):
        named |= {e for g in m for e in g.split(",") if e}
    assert named and named <= extras, (named - extras)


def test_entrypoints_import():
    for spec in PYP["project"]["scripts"].values():
        mod, fn = spec.split(":")
        assert callable(getattr(importlib.import_module(mod), fn)), spec


def test_package_data_globs_match_files():
    import glob
    for pkg, pats in PYP["tool"]["setuptools"]["package-data"].items():
        for pat in pats:
            assert glob.glob(os.path.join(ROOT, pkg.replace(".", "/"), pat)), pat


def test_version_and_license_files():
    assert re.match(r"^\d+\.\d+\.\d+$", PYP["project"]["version"])
    for f in PYP["project"]["license-files"]:
        assert os.path.exists(os.path.join(ROOT, f)), f


V1_FLAGS = ("--sessions", "--ctx", "--cache-bits", "--k-bits", "--v-bits", "--num-draft", "--draft-policy", "--model-id", "--chat-template",
            "--default-max-tokens", "--admin-knobs", "--kv-mode", "--no-kv-disk", "--prefill-chunk", "--mtp-depth", "--cache-limit-mb",
            "--slot-save-path", "--dflash-dir", "--ngram-ram", "--default-temperature", "--default-reasoning-effort", "--no-thinking")


def _server_src():
    d = os.path.join(ROOT, "kyojin_core", "server")
    return "\n".join(open(os.path.join(d, f), errors="ignore").read() for f in os.listdir(d) if f.endswith(".py"))


def test_v1_cli_flags_are_still_recognised():
    src = _server_src()
    assert not [f for f in V1_FLAGS if f'"{f}"' not in src]                 # accepted, mapped or refused with the V2 way (README: Options)


def test_readme_endpoints_are_routes():
    src = _server_src()
    eps = ("/v1/chat/completions", "/v1/completions", "/v1/models", "/v1/tokenize", "/v1/stats", "/health", "/metrics", "/admin/flags")
    assert all(e in README for e in eps) and not [e for e in eps if f'"{e}"' not in src]


def test_container_and_service_files_named_in_readme():
    for f in ("docker/Dockerfile", "docker/Dockerfile.cuda", "docker/compose.yaml", "packaging/systemd/kyojin.service", "flake.nix", "tools/client_smoke.py"):
        assert os.path.exists(os.path.join(ROOT, f)), f


def test_pending_cells_use_the_one_release_tag():
    """README cells the release sweep has not filled carry exactly [TBD_RC4] (grep-able); no other placeholder, none in the release notes"""
    other = re.findall(r"\b(?:TBD|TODO|FIXME|XXX)[_A-Z0-9]*", README + open(os.path.join(ROOT, "docs/RELEASE_NOTES_V2.md"), encoding="utf-8").read())
    assert set(other) <= {"TBD_RC4"}, set(other)
    assert "TBD_RC4" not in open(os.path.join(ROOT, "docs/RELEASE_NOTES_V2.md"), encoding="utf-8").read()
