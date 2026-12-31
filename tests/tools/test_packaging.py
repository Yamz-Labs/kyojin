"""F22 packaging lint (static, CPU, no docker / nix needed): the container, the flake and the CI workflows point at files that exist,
use extras / dependencies the project declares, start the real server, and never publish anything (no push, no registry login, read-only
permissions). The real builds run in .github/workflows/packaging.yml."""
import os
import re
import tomllib

import pytest

yaml = pytest.importorskip("yaml")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DOCKERFILE = os.path.join(ROOT, "docker", "Dockerfile")
FLAKE = os.path.join(ROOT, "flake.nix")
WF = os.path.join(ROOT, ".github", "workflows")


def read(p):
    with open(p, encoding="utf-8") as fh:
        return fh.read()


def instructions(text):
    """Dockerfile -> [(INSTRUCTION, args)] with continuation lines joined"""
    out, cur = [], ""
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        cur += " " + s.rstrip("\\").strip()
        if not s.endswith("\\"):
            ins, _, args = cur.strip().partition(" ")
            out.append((ins.upper(), args.strip()))
            cur = ""
    return out


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "Dockerfile.cuda"])
def test_dockerfile_copies_existing_paths_and_starts_the_server(dockerfile):
    ins = instructions(read(os.path.join(ROOT, "docker", dockerfile)))
    copies = [a.split() for i, a in ins if i == "COPY"]
    assert copies
    for parts in copies:
        if any(p.startswith("--from=") for p in parts):                      # multi-stage: a path of the build stage, not of the repo
            continue
        for src in [p for p in parts[:-1] if not p.startswith("--")]:
            assert src == "." or os.path.exists(os.path.join(ROOT, src)), f"COPY {src}: not in the repo"
    entry = next(a for i, a in ins if i == "ENTRYPOINT")
    argv = __import__("json").loads(entry)
    assert argv[:3] == ["python", "-m", "kyojin_core.server"]
    assert os.path.isfile(os.path.join(ROOT, "kyojin_core", "server", "__main__.py"))
    assert argv[argv.index("--device") + 1] in ("rocm", "cuda", "mlx", "cpu") and argv[argv.index("--host") + 1] == "0.0.0.0"
    assert argv[argv.index("--device") + 1] != "rocm", "torch-ROCm is --device cuda; rocm silently takes the generic path"
    port = argv[argv.index("--port") + 1]
    assert any(i == "EXPOSE" and a == port for i, a in ins)
    hc = next(a for i, a in ins if i == "HEALTHCHECK")
    assert f":{port}/health" in hc and '"/health"' in read(os.path.join(ROOT, "kyojin_core", "server", "http.py"))
    runs = " ".join(a for i, a in ins if i == "RUN")
    proj = tomllib.loads(read(os.path.join(ROOT, "pyproject.toml")))["project"]
    extra = {"Dockerfile": "rocm", "Dockerfile.cuda": "cuda"}[dockerfile]          # the backend extra each image serves
    for dep in proj["dependencies"] + proj["optional-dependencies"][extra] + ["torch"]:
        name = re.split(r"[<>=!~ ;\[]", dep)[0]
        assert name in runs or name.replace("-", "_") in runs, f"{dockerfile}: {dep} (base or extra {extra}) not installed"
    assert "--mount=" not in runs                                            # the legacy builder (no buildx) refuses RUN --mount
    assert "python -m kyojin_core.ext.build" in runs and os.path.isfile(os.path.join(ROOT, "kyojin_core", "ext", "build.py"))
    assert "--arch" in runs                                                  # no GPU at build time: the arch is explicit


def test_dockerignore_keeps_the_build_context_clean():
    ign = read(os.path.join(ROOT, ".dockerignore")).split()
    for must in (".git", "kyojin_core/ext/_build", "**/__pycache__"):
        assert must in ign


def test_flake_matches_the_project():
    nix = read(FLAKE)
    proj = tomllib.loads(read(os.path.join(ROOT, "pyproject.toml")))["project"]
    for dep in proj["dependencies"]:
        name = re.split(r"[<>=!~ ;\[]", dep)[0]
        assert f"pp.{name}" in nix, f"flake.nix misses the dependency {name}"
    for mod in re.findall(r'"(kyojin_core[a-z_.]*)"', nix):
        assert os.path.exists(os.path.join(ROOT, *mod.split("."))) or os.path.isfile(os.path.join(ROOT, *mod.split(".")) + ".py"), mod
    deps = re.search(r"\n\s*dependencies = \[([^\]]*)\]", nix).group(1).split()
    base = [re.split(r"[<>=!~ ;\[]", d)[0].lower() for d in tomllib.loads(read(os.path.join(ROOT, "pyproject.toml")))["project"]["dependencies"]]
    assert sorted(d.removeprefix("pp.").replace("_", "-") for d in deps) == sorted(base)   # the base only: an extra drags torch from source
    assert "pytestFlagsArray" not in nix                                     # refused by nixpkgs-unstable ("broken": deprecated argument)
    for t in re.findall(r'"(tests/[^"]+\.py)"', nix):
        assert os.path.isfile(os.path.join(ROOT, t)), t
    assert nix.count("{") == nix.count("}") and nix.count("[") == nix.count("]")


def workflows():
    return [(f, read(os.path.join(WF, f))) for f in sorted(os.listdir(WF)) if f.endswith((".yml", ".yaml"))]


@pytest.mark.parametrize("name,text", workflows())
def test_workflows_parse_and_never_publish(name, text):
    doc = yaml.safe_load(text)
    assert isinstance(doc, dict) and doc.get("jobs"), name
    low = text.lower()
    for bad in ("docker push", "push: true", "docker/login-action", "gh release", "twine upload", "pypa/gh-action-pypi-publish"):
        assert bad not in low, f"{name}: {bad}"
    perms = doc.get("permissions")
    if perms is not None:
        assert all(v in ("read", "none") for v in (perms.values() if isinstance(perms, dict) else [perms])), f"{name}: {perms}"
    for job in doc["jobs"].values():
        for step in job.get("steps", []):
            run = step.get("run", "")
            for path in re.findall(r"-f (\S+)", run):
                assert os.path.exists(os.path.join(ROOT, path)), f"{name}: {path}"


def test_packaging_workflow_builds_both():
    doc = yaml.safe_load(read(os.path.join(WF, "packaging.yml")))
    runs = " ".join(s.get("run", "") for j in doc["jobs"].values() for s in j.get("steps", []))
    assert "docker build -f docker/Dockerfile" in runs and "nix flake check" in runs
    assert doc["permissions"] == {"contents": "read"}


# ---- graceful stop: the disk KV tier writes its queued checkpoints after SIGTERM, the documented stop timeouts must leave it the time ----
STOP_S = 120


def _seconds(v):
    if re.fullmatch(r"\d+", str(v).strip()):                                           # a bare number is seconds (systemd, compose)
        return int(v)
    m = re.fullmatch(r"(?:(\d+)m)?(?:(\d+)s)?", str(v).strip())
    assert m and any(m.groups()), v
    return int(m.group(1) or 0) * 60 + int(m.group(2) or 0)


def _run_examples():
    """every `docker run` / `podman run` command line shipped in the Dockerfiles, docs and READMEs (backslash continuations joined)"""
    paths = [os.path.join(ROOT, "docker", f) for f in os.listdir(os.path.join(ROOT, "docker")) if f.startswith("Dockerfile")]
    for top in (ROOT, os.path.join(ROOT, "docs")):
        paths += [os.path.join(top, f) for f in os.listdir(top) if f.endswith(".md")]
    for p in sorted(paths):
        text = re.sub(r"\\\n[#\s]*", " ", read(p))
        for line in text.splitlines():
            for m in re.finditer(r"(?:docker|podman) run\b[^`\n|]*", line):
                yield os.path.relpath(p, ROOT), m.group(0)


def _kv_disk(cmd):
    return re.search(r"--kv-disk(?![-\w])", cmd) is not None


def test_both_images_stop_with_sigterm():
    for f in ("Dockerfile", "Dockerfile.cuda"):
        assert ("STOPSIGNAL", "SIGTERM") in instructions(read(os.path.join(ROOT, "docker", f))), f


def test_run_examples_with_the_disk_tier_carry_the_stop_timeout():
    seen = 0
    for where, cmd in _run_examples():
        if _kv_disk(cmd):
            seen += 1
            m = re.search(r"--stop-timeout[ =](\d+)", cmd)
            assert m and int(m.group(1)) >= STOP_S, f"{where}: `{cmd.strip()}` uses --kv-disk without --stop-timeout >= {STOP_S}"
    assert seen >= 2                                                                     # one per image at least: the check reads real examples


def test_compose_services_with_the_disk_tier_have_the_grace_period():
    yaml = pytest.importorskip("yaml")
    services = yaml.safe_load(read(os.path.join(ROOT, "docker", "compose.yaml")))["services"]
    assert services
    for name, s in services.items():
        if _kv_disk(" ".join(map(str, s.get("command") or []))):
            assert _seconds(s.get("stop_grace_period", "10s")) >= STOP_S, name
            assert s.get("stop_signal", "SIGTERM") == "SIGTERM", name


def test_service_units_leave_the_stop_its_time():
    units = []
    for dp, dn, fn in os.walk(os.path.join(ROOT, "packaging")):
        units += [os.path.join(dp, f) for f in fn if f.endswith((".service", ".plist"))]
    assert {os.path.splitext(u)[1] for u in units} == {".service", ".plist"}
    for u in units:
        text = read(u)
        if u.endswith(".service"):                                                        # systemd: default TimeoutStopSec 90 s
            m = re.search(r"^TimeoutStopSec=(\S+)", text, re.M)
            assert m and _seconds(m.group(1)) >= STOP_S, u
            assert re.search(r"^KillSignal=SIGTERM", text, re.M) or "KillSignal" not in text, u
        else:                                                                             # launchd: default ExitTimeOut 20 s; MLX has the tier on by default
            import plistlib
            d = plistlib.loads(text.encode())
            assert d.get("ExitTimeOut", 20) >= STOP_S, u


@pytest.mark.parametrize("dockerfile", ["Dockerfile", "Dockerfile.cuda"])
def test_extension_layer_copies_only_what_the_build_reads(dockerfile, tmp_path):
    """the native-extension layer depends on the extension sources only: an ext/mlx (or any Python) edit must not invalidate the cached
    nvcc / hipcc compile. The files copied before `python -m kyojin_core.ext.build` are enough to start it (replayed here in an empty dir)."""
    import shutil
    import subprocess
    import sys
    ins = instructions(read(os.path.join(ROOT, "docker", dockerfile)))
    runs = [k for k, (i, a) in enumerate(ins) if i == "RUN" and "python -m kyojin_core.ext.build" in a]
    assert len(runs) == 1
    start = max(k for k, (i, _) in enumerate(ins[:runs[0]]) if i == "FROM") + 1
    srcs = []
    for i, a in ins[start:runs[0]]:
        if i == "COPY":
            parts = [p for p in a.split() if not p.startswith("--")]
            srcs += parts[:-1]
    assert srcs
    srcs = [s for s in srcs if not s.startswith("kyojin_core/ext/ck_fmha/")]               # the CK FMHA layer (own RUN, before the extension) copies its build script + shim only
    assert srcs
    for s in srcs:
        assert s.startswith("kyojin_core/"), s
        assert not "kyojin_core/ext/mlx".startswith(s.rstrip("/")), f"{s} pulls ext/mlx into the extension layer"
        assert s.rstrip("/") not in ("kyojin_core", "kyojin_core/ext"), s
        src = os.path.join(ROOT, s)
        dst = tmp_path / s
        if os.path.isdir(src):
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "_build"))
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
    r = subprocess.run([sys.executable, "-m", "kyojin_core.ext.build", "--help"], cwd=str(tmp_path), capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(tmp_path)}, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "--arch" in r.stdout


def test_rocm_image_builds_the_pinned_ck_fmha_library():
    """The v2-rocm image ships libckmla.so (CK MLA attention) built from the pinned composable_kernel, and the runtime finds it through EXL3_CKMLA_SO."""
    ins = instructions(open(DOCKERFILE).read())
    run = " ".join(a for i, a in ins if i == "RUN" and "build_mla.sh" in a)
    assert run and "gfx1151" in run and "EXL3_CKMLA_OUT=/opt/kyojin/ck-fmha/libckmla.so" in run and "test -s" in run
    args = dict(a.split("=", 1) for i, a in ins if i == "ARG" and "=" in a)
    assert len(args["CK_PIN"]) == 40 and "CK_PIN" in run
    env = " ".join(a for i, a in ins if i == "ENV")
    assert "EXL3_CKMLA_SO=/opt/kyojin/ck-fmha/libckmla.so" in env
    copies = [a for i, a in ins if i == "COPY"]
    assert any("kyojin_core/ext/ck_fmha/build_mla.sh" in c and "ckmla_shim.cpp" in c for c in copies)
    assert next(n for n, (i, a) in enumerate(ins) if "build_mla.sh" in a) < next(n for n, (i, a) in enumerate(ins) if i == "COPY" and a.strip().startswith(". "))
