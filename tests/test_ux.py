# SPDX-License-Identifier: MIT
"""CPU unit tests for the zero-dependency UX (launch, connect, top, installers)."""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from kyojin_core.cli import build_parser, main
from kyojin_core.ux import connect as connect_mod
from kyojin_core.ux import hardware as hw_mod
from kyojin_core.ux import launch as launch_mod
from kyojin_core.ux import servers
from kyojin_core.ux import top as top_mod
from kyojin_core.ux.hardware import Hardware
from kyojin_core.ux.models import ModelSpec, Source, UxError, find_model, load_catalog, select_model

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _roomy_disk(monkeypatch):
    """the downloads here are fakes: the free space of the machine running them must not refuse one"""
    monkeypatch.setattr(launch_mod.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**13))


@pytest.fixture(autouse=True)
def _no_launched_server(monkeypatch, tmp_path):
    """the notes of this machine's real launches must not steer `connect`"""
    monkeypatch.setattr(servers, "state_dir", lambda: tmp_path / "run")


def test_hardware_apple_silicon_detection(monkeypatch):
    monkeypatch.setattr(hw_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hw_mod.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(hw_mod, "_ram_gb", lambda: 64.0)
    monkeypatch.setattr(hw_mod, "_cpu_name", lambda: "Test Silicon")
    hw = hw_mod.detect_hardware()
    assert hw.backend == "mlx"
    assert hw.unified is True
    assert hw.memory_gb == 64.0


def test_hardware_nvidia_linux_detection(monkeypatch):
    monkeypatch.setattr(hw_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(hw_mod.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(hw_mod, "_ram_gb", lambda: 128.0)
    monkeypatch.setattr(hw_mod.shutil, "which", lambda name: "/usr/bin/nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(hw_mod, "_run_quiet", lambda cmd, timeout=3.0: "NVIDIA RTX 4090, 24564")
    hw = hw_mod.detect_hardware()
    assert hw.backend == "cuda"
    assert hw.unified is False
    assert hw.vram_gb == pytest.approx(24564 / 1024, abs=0.01)
    assert hw.accelerator.startswith("NVIDIA")


@pytest.mark.parametrize("gtt, usable", [(120, 120.5), (62, 62.5)])
def test_hardware_strix_halo_without_rocm_tools(monkeypatch, tmp_path, gtt, usable):
    """no rocm-smi, the card is card1, and the memory is what the driver lends the GPU, not the whole RAM"""
    dev, node = tmp_path / "drm/card1/device", tmp_path / "kfd/1"
    dev.mkdir(parents=True), node.mkdir(parents=True)
    (dev / "mem_info_vram_total").write_text(str(1 << 29)), (dev / "mem_info_gtt_total").write_text(str(gtt << 30))
    (node / "properties").write_text("simd_count 80\ngfx_target_version 110501\n")
    monkeypatch.setattr(hw_mod, "DRM", str(tmp_path / "drm")), monkeypatch.setattr(hw_mod, "KFD", str(tmp_path / "kfd"))
    monkeypatch.setattr(hw_mod.platform, "system", lambda: "Linux"), monkeypatch.setattr(hw_mod.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(hw_mod, "_ram_gb", lambda: 124.0), monkeypatch.setattr(hw_mod.shutil, "which", lambda name: None)
    hw = hw_mod.detect_hardware()
    assert (hw.backend, hw.vendor, hw.unified, hw.memory_gb) == ("cuda", "amd", True, usable) and "Strix Halo" in hw.accelerator


@pytest.mark.skipif(os.name == "nt", reason="install.sh is for macOS and Linux")
@pytest.mark.parametrize("target, works", [("110501", True), ("120001", False), ("", False)])
def test_installer_on_an_amd_card(tmp_path, target, works):
    """AMD's torch and SDK are installed for Strix Halo, and never with Python 3.13; another card gets a clear message, not a broken engine"""
    node = tmp_path / "kfd" / "1"
    node.mkdir(parents=True)
    (node / "properties").write_text(f"gfx_target_version {target}\n" if target else "cpu_cores_count 16\n")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "KYOJIN_DRY_RUN": "1", "KYOJIN_KFD": str(tmp_path / "kfd"), "KYOJIN_EXTRAS": "rocm,chat,add", "KYOJIN_REPO_URL": "https://example.invalid/k.tar.gz"}
    r = subprocess.run(["sh", str(ROOT / "install.sh")], capture_output=True, text=True, timeout=20, env=env)
    if works:
        assert r.returncode == 0 and "AMD gfx1151: torch 2." in r.stdout and "3.13" not in r.stdout, r.stdout + r.stderr
    else:
        assert r.returncode == 1 and ("gfx1201" if target else "not visible") in r.stderr


def test_catalog_selection_by_memory():
    models = load_catalog()
    big = select_model(Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 256, 256, True), models)
    mid = select_model(Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 36, 36, True), models)
    small = select_model(Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 16, 16, True), models)
    assert big.rank >= mid.rank >= small.rank
    assert mid.min_ram_gb <= 36
    assert small.min_ram_gb <= 16
    with pytest.raises(UxError):
        select_model(Hardware("Linux", "x86_64", "CPU", "cpu", "vendor-b", 4, 0, False), models)
    assert find_model(big.id, models) == big


def test_launch_dry_run_never_downloads_or_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(launch_mod, "detect_hardware", lambda: Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 64, 64, True))
    called = []
    args = build_parser().parse_args(["launch", "--dry-run", "--models-dir", str(tmp_path), "--port", "8099"])
    rc = launch_mod.launch_main(
        args,
        hw=Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 32, 32, True),
        runner=lambda cmd: called.append(("runner", cmd)) or 0,
        downloader=lambda *a, **k: called.append(("download", a)) or str(tmp_path),
    )
    assert rc == 0
    assert called == []
    out = capsys.readouterr().out
    assert "kyojin_core.server" in out
    assert "--dry-run" not in out
    assert "command:" in out


def test_launch_downloads_missing_catalog_model_and_starts(tmp_path):
    model = ModelSpec("tiny-test", "Tiny Test", "example/Tiny-Test", "Q4", ("mlx",), 1, 1, 99)
    hw = Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 64, 64, True)
    fetched = []
    started = []

    def fake_download(repo, local_dir=None, **kw):
        fetched.append((repo, local_dir))
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "config.json").write_text("{}", encoding="utf-8")
        return str(local_dir)

    args = build_parser().parse_args(["launch", "--models-dir", str(tmp_path), "--port", "8098"])
    rc = launch_mod.launch_main(args, hw=hw, catalog=[model], downloader=fake_download,
                                runner=lambda cmd: started.append(cmd) or 0)
    assert rc == 0
    assert fetched == [("example/Tiny-Test", str(tmp_path / model.id))]
    assert started and started[0][started[0].index("--port") + 1] == "8098"
    assert "--device" in started[0] and started[0][started[0].index("--device") + 1] == hw.backend


def test_catalog_entries_are_pinned_and_fit_the_machines_we_run():
    models = load_catalog()
    assert len({m.id for m in models}) == len(models)
    for m in models:
        assert m.size_gb > 0
        assert all(s.repo.count("/") == 1 and s.revision and len(s.revision) == 40 for s in m.sources), m.id
        assert not m.drafter or m.drafter.split("/")[0] in {s.dir for s in m.extra}
    pick = lambda *a: select_model(Hardware("x", "x", "x", *a), models).id
    assert pick("cuda", "nvidia", 31.2, 23.99, False) == "muse-glimmer-1.5"      # an RTX 4090 reports 23.99 GB
    assert pick("cuda", "nvidia", 32, 12.0, False) == "nanbeige-4.3-3b"           # no Muse fits a 12 GB card
    assert pick("cuda", "nvidia", 32, 15.99, False) == "nanbeige-4.3-3b"          # nor a 16 GB one: torch holds 14.93 GiB of 3-bit Muse weights
    assert pick("cuda", "nvidia", 32, 19.99, False) == "muse-glimmer-1.5-24gb"
    assert pick("cuda", "amd", 124.9, 124.9, True) == "mistral-5-nano"
    hy = find_model("hy4.1-flash", models)                                          # by id or by name, and only when asked for
    assert hy is find_model("Hy4.1 Flash", models) and (hy.repo, hy.size_gb, hy.backends) == ("Honkware/Hy4.1-flash-exl3-4.0bpw", 116.0, ("mlx", "cuda"))
    assert pick("mlx", "apple", 256, 256, True) == "mistral-5-nano"              # never a 416 GB download by surprise
    assert pick("mlx", "apple", 64, 64, True) == "muse-glimmer-1.5"
    assert [pick("mlx", "apple", gb, gb, True) for gb in (32, 24, 18, 16, 8)] == [
        "muse-glimmer-1.5-24gb", "muse-glimmer-1.5-24gb", "nanbeige-4.3-3b", "nanbeige-4.3-3b", "nanbeige-4.3-3b"]


def test_launch_resumes_an_interrupted_download_and_serves_the_drafter(tmp_path):
    model = ModelSpec("two", "Two", "example/Main", "Q4", ("mlx",), 1, 1, 99, revision="a" * 40,
                      extra=(Source("example/Draft", "b" * 40, ("model.safetensors",), "drafter"),), drafter="drafter")
    hw = Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 64, 64, True)
    fetched, started, cut = [], [], [True]

    def fake_download(repo, revision=None, local_dir=None, allow_patterns=None):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "config.json").write_text("{}", encoding="utf-8")
        if cut[0]:
            raise OSError("connection lost")
        fetched.append((repo, revision[0], Path(local_dir).name, allow_patterns))

    def run():
        args = build_parser().parse_args(["launch", "--models-dir", str(tmp_path)])
        return launch_mod.launch_main(args, hw=hw, catalog=[model], downloader=fake_download, runner=lambda cmd: started.append(cmd) or 0)

    assert run() == 2 and not started
    cut[0] = False
    assert run() == 0
    assert fetched == [("example/Main", "a", "two", None), ("example/Draft", "b", "drafter", ["model.safetensors"])]
    assert started[0][-2:] == ["--dflash-dir", str(tmp_path / "two" / "drafter")]
    assert run() == 0 and len(fetched) == 2


@pytest.mark.parametrize("vram, unified, drafts", [(22.5, False, True), (18, False, False), (32, True, False)])
def test_a_drafter_is_fetched_and_served_only_where_it_fits(tmp_path, vram, unified, drafts):
    hw = Hardware("Linux", "x86_64", "Card", "mlx" if unified else "cuda", "v", 64, vram, unified)
    fetched, started = [], []

    def fake_download(repo, revision=None, local_dir=None, allow_patterns=None):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        fetched.extend(allow_patterns)
    args = build_parser().parse_args(["launch", "--models-dir", str(tmp_path), "--model-id", "muse-glimmer-1.5-24gb"])
    run = lambda: launch_mod.launch_main(args, hw=hw, downloader=fake_download, runner=lambda cmd: started.append(cmd) or 0)
    assert run() == 0 and run() == 0                                            # the second start finds it complete
    draft = "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
    assert fetched == ["Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf"] + [draft] * drafts
    for cmd in started:
        assert ("--dflash-dir" in cmd) == drafts and (not drafts or cmd[-1] == str(tmp_path / "muse-glimmer-1.5-24gb" / "drafter" / draft))
    assert find_model("muse-glimmer-1.5-24gb").on(hw).size_gb == (16.0 if drafts else 14.1)


def test_launch_takes_the_revision_of_the_environment_into_its_own_folder(tmp_path, monkeypatch, capsys):
    model = ModelSpec("two", "Two", "example/Main", "Q4", ("mlx",), 1, 1, 99, revision="a" * 40,
                      extra=(Source("example/Draft", "b" * 40, (), "drafter"),))
    hw = Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 64, 64, True)
    fetched, started = [], []

    def fake_download(repo, revision=None, local_dir=None):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "config.json").write_text("{}", encoding="utf-8")
        fetched.append((repo, revision))

    def run(*extra):
        args = build_parser().parse_args(["launch", "--models-dir", str(tmp_path), *extra])
        rc = launch_mod.launch_main(args, hw=hw, catalog=[model], downloader=fake_download, runner=lambda cmd: started.append(cmd) or 0)
        return rc, started[-1][started[-1].index("--model") + 1] if started else None

    monkeypatch.delenv("KYOJIN_MODEL_REVISION", raising=False)
    assert run() == (0, str(tmp_path / "two")) and fetched == [("example/Main", "a" * 40), ("example/Draft", "b" * 40)]
    fetched.clear()
    monkeypatch.setenv("KYOJIN_MODEL_REVISION", "quant/4.0bpw")
    assert run() == (0, str(tmp_path / "two@quant-4.0bpw"))
    assert fetched == [("example/Main", "quant/4.0bpw"), ("example/Draft", "b" * 40)]        # the other repositories keep their pins
    assert "example/Main@quant/4.0bpw" in capsys.readouterr().out
    fetched.clear()
    assert run()[0] == 0 and fetched == []                                                    # complete: not fetched again
    monkeypatch.setenv("KYOJIN_MODEL_REVISION", "a" * 40)                                     # the catalog's own: the catalog's folder
    assert run() == (0, str(tmp_path / "two")) and fetched == []


def test_launch_refuses_a_revision_that_holds_no_model(tmp_path, monkeypatch, capsys):
    model = ModelSpec("one", "One", "example/Main", "Q4", ("mlx",), 1, 1, 99, revision="a" * 40)
    hw = Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 64, 64, True)
    monkeypatch.setenv("KYOJIN_MODEL_REVISION", "empty-branch")
    args = build_parser().parse_args(["launch", "--models-dir", str(tmp_path)])
    started = []
    rc = launch_mod.launch_main(args, hw=hw, catalog=[model], downloader=lambda *a, **k: None, runner=lambda cmd: started.append(cmd) or 0)
    assert rc == 2 and not started and "holds no model files" in capsys.readouterr().err
    assert not (tmp_path / "one@empty-branch" / ".kyojin-download.json").exists()


def test_launch_refuses_a_download_larger_than_the_disk(tmp_path, capsys):
    model = ModelSpec("huge", "Huge", "example/Huge", "Q4", ("mlx",), 1, 1, 99, size_gb=1e9)
    hw = Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 64, 64, True)
    args = build_parser().parse_args(["launch", "--models-dir", str(tmp_path)])
    assert launch_mod.launch_main(args, hw=hw, catalog=[model], downloader=lambda *a, **k: pytest.fail("downloaded"), runner=lambda cmd: 0) == 2
    assert "on disk" in capsys.readouterr().err


MAC = lambda gb: Hardware("Darwin", "arm64", "Silicon", "mlx", "apple", gb, gb, True)
CARD = lambda vram, ram: Hardware("Linux", "x86_64", "Card", "cuda", "nvidia", ram, vram, False)
APU = lambda gb: Hardware("Linux", "x86_64", "APU", "cuda", "amd", gb, gb, True)


@pytest.mark.parametrize("model_id, hw, more, need, has", [
    ("deepseek-v4.1-flash", CARD(23.99, 64), [], "needs a Mac with 256 GB of memory", "23.99 GB on the card and 64.0 GB of RAM"),
    ("deepseek-v4.1-flash", MAC(64), [], "needs 256 GB of memory", "64.0 GB of memory"),
    ("qwen4-35b-a3b", MAC(256), [], "needs an NVIDIA or AMD GPU with 23 GB of memory", "256.0 GB of memory"),
    ("qwen4-35b-a3b", MAC(256), ["--device", "mlx"], "needs an NVIDIA or AMD GPU with 23 GB of memory", "256.0 GB of memory"),
    ("qwen4-35b-a3b", CARD(16, 64), [], "needs 23 GB on the graphics card and 48 GB of RAM", "16.0 GB on the card"),
    ("qwen4-35b-a3b", CARD(24, 32), [], "needs 23 GB on the graphics card and 48 GB of RAM", "32.0 GB of RAM"),
    ("glm-5.3-flash", APU(62.4), ["--dry-run"], "needs 120 GB of memory", "62.4 GB of memory"),
])
def test_launch_refuses_a_model_that_does_not_fit_before_the_download(tmp_path, capsys, model_id, hw, more, need, has):
    args = build_parser().parse_args(["launch", "--models-dir", str(tmp_path), "--model-id", model_id, *more])
    never = lambda *a, **k: pytest.fail("downloaded or started")
    assert launch_mod.launch_main(args, hw=hw, downloader=never, runner=never) == 2
    err = capsys.readouterr().err
    assert need in err and has.replace("23.99", "24.0") in err and "Nothing was downloaded" in err and "--model PATH" in err
    assert not list(tmp_path.iterdir())


def test_launch_serves_a_model_that_does_not_fit_when_it_is_already_on_the_disk(tmp_path):
    """--model PATH insists; so does a catalog model fetched before (the server has its own memory check)"""
    model = ModelSpec("big", "Big", "example/Big", "Q4", ("mlx",), 256, 256, 99)
    (tmp_path / "big").mkdir()
    (tmp_path / "big" / "config.json").write_text("{}", encoding="utf-8")
    started, never = [], lambda *a, **k: pytest.fail("downloaded")
    for how in (["--model", str(tmp_path / "big")], ["--models-dir", str(tmp_path), "--model-id", "big", "--no-download"]):
        args = build_parser().parse_args(["launch", *how])
        assert launch_mod.launch_main(args, hw=MAC(64), catalog=[model], downloader=never, runner=lambda cmd: started.append(cmd) or 0) == 0
    assert len(started) == 2 and all(str(tmp_path / "big") in cmd for cmd in started)


@pytest.mark.parametrize("model_id, hw, more", [("qwen4-35b-a3b", CARD(23.99, 64), []), ("qwen4-35b-a3b", APU(124.9), ["--device", "rocm"]),
                                                ("deepseek-v4.1-flash", MAC(256), []), ("glm-5.3-flash", APU(124.9), ["--device", "cuda:0"])])
def test_launch_accepts_a_named_model_that_fits(tmp_path, capsys, model_id, hw, more):
    args = build_parser().parse_args(["launch", "--models-dir", str(tmp_path), "--model-id", model_id, "--dry-run", *more])
    assert launch_mod.launch_main(args, hw=hw) == 0
    assert "will download" in capsys.readouterr().out


def test_launch_on_the_processor_is_the_users_choice(tmp_path):
    never = lambda *a, **k: pytest.fail("downloaded or started")
    args = build_parser().parse_args(["launch", "--models-dir", str(tmp_path), "--model-id", "qwen4-35b-a3b", "--device", "cpu", "--dry-run"])
    assert launch_mod.launch_main(args, hw=CARD(8, 16), downloader=never, runner=never) == 0


def test_launch_local_missing_and_no_download(tmp_path):
    args = build_parser().parse_args(["launch", "--model", str(tmp_path / "missing")])
    hw = Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 64, 64, True)
    assert launch_mod.launch_main(args, hw=hw, runner=lambda cmd: 0) == 2
    args2 = build_parser().parse_args(["launch", "--models-dir", str(tmp_path), "--no-download"])
    model = ModelSpec("absent", "Absent", "example/Absent", "Q4", ("mlx",), 1, 1, 1)
    assert launch_mod.launch_main(args2, hw=hw, catalog=[model], runner=lambda cmd: 0) == 2


def test_connect_dry_run_is_default_and_safe(tmp_path, capsys):
    target = tmp_path / "claude" / "settings.json"
    args = build_parser().parse_args(["connect", "claude", "--config", str(target), "--url", "http://localhost:8080/v1"])
    assert main(["connect", "claude", "--config", str(target), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry-run" in out
    assert not target.exists()
    assert "ANTHROPIC_BASE_URL" in out
    assert "/v1/messages" in out
    assert args.target == "claude"


def test_connect_write_claude_merges_and_preserves(tmp_path, capsys):
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({"theme": "dark", "env": {"KEEP": "1"}}), encoding="utf-8")
    rc = connect_mod.connect_main(build_parser().parse_args([
        "connect", "claude", "--config", str(target), "--write", "--model", "my-model", "--url", "http://127.0.0.1:9000/",
    ]))
    assert rc == 0
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["theme"] == "dark"
    assert data["env"]["KEEP"] == "1"
    assert data["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9000"
    assert data["env"]["ANTHROPIC_MODEL"] == "my-model"
    assert "wrote" in capsys.readouterr().out


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
@pytest.mark.parametrize("mode", [0o600, 0o644])
def test_connect_write_keeps_the_permissions_and_the_first_file(tmp_path, capsys, mode):
    """the settings can hold an API key: a private file stays private, its copy too, and a second run does not replace the copy"""
    real, target, kept = tmp_path / "dotfiles.json", tmp_path / "settings.json", tmp_path / "dotfiles.json.before-kyojin"
    before = json.dumps({"env": {"ANTHROPIC_API_KEY": "k"}})
    real.write_text(before)
    real.chmod(mode)
    target.symlink_to(real)
    for port in (9000, 9001):
        assert main(["connect", "claude", "--config", str(target), "--write", "--model", "m", "--ctx", "65536", "--url", f"http://127.0.0.1:{port}"]) == 0
        assert (str(kept) in capsys.readouterr().out) == (port == 9000)
    assert target.is_symlink() and "9001" in real.read_text() and kept.read_text() == before
    assert {p.stat().st_mode & 0o777 for p in (real, kept)} == {mode}
    new = tmp_path / "new" / "settings.json"
    assert main(["connect", "claude", "--config", str(new), "--write", "--model", "m", "--ctx", "65536"]) == 0
    assert new.stat().st_mode & 0o777 == 0o600 and [p.name for p in new.parent.iterdir()] == ["settings.json"]


def test_a_port_in_use_is_said_before_the_download_and_the_load(tmp_path, capsys):
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
        asked = []
        args = build_parser().parse_args(["launch", "--port", str(port), "--models-dir", str(tmp_path)])
        hw = Hardware("Darwin", "arm64", "Silicon", "mlx", "vendor-a", 256, 256, True)
        assert launch_mod.launch_main(args, hw=hw, downloader=lambda *a, **k: asked.append(a)) == 2
        assert f"port {port} is already used" in capsys.readouterr().err and not asked
        from kyojin_core.server.__main__ import main as serve
        with pytest.raises(SystemExit, match=f"port {port} is already used"):
            serve(["--model", str(tmp_path / "none"), "--device", "cpu", "--port", str(port)])


@pytest.mark.skipif(os.name == "nt", reason="install.sh is for macOS and Linux")
@pytest.mark.parametrize("have, says", [((), "CUDA toolkit"), (("nvcc",), "C++ compiler"), (("nvcc", "c++"), None)])
def test_installer_on_nvidia_asks_for_the_compilers_before_the_download(tmp_path, have, says):
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("sh", "uname", "mkdir", "dirname", "id", "cat", "sed", "grep", "ln", "getconf", "awk", "head", "tr"):
        if shutil.which(name):
            (tools / name).symlink_to(shutil.which(name))
    for name in have:
        (tools / name).write_text("#!/bin/sh\n")
        (tools / name).chmod(0o755)
    python, log = tmp_path / "home" / "venv" / "bin" / "python", tmp_path / "log"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\n')
    python.chmod(0o755)
    env = {"PATH": str(tools), "HOME": str(tmp_path), "KYOJIN_HOME": str(tmp_path / "home"), "KYOJIN_BIN_DIR": str(tmp_path / "bin"), "KYOJIN_PYTHON": sys.executable,
           "KYOJIN_EXTRAS": "cuda,chat", "KYOJIN_REPO_URL": "https://example.invalid/k.tar.gz", "CUDA_HOME": str(tmp_path / "no-cuda"), "SHELL": "/bin/sh"}
    r = subprocess.run(["sh", str(ROOT / "install.sh")], capture_output=True, text=True, timeout=20, env=env)
    if says:
        assert r.returncode == 1 and says in r.stderr and not (log.exists() and "install" in log.read_text())
    else:
        assert r.returncode == 0 and "kyojin_core.ext.build" in log.read_text(), r.stderr


def test_connect_write_opencode_and_hermes(tmp_path):
    oc = tmp_path / "opencode.json"
    assert connect_mod.connect_main(build_parser().parse_args([
        "connect", "opencode", "--config", str(oc), "--write", "--url", "http://localhost:8123",
    ])) == 0
    data = json.loads(oc.read_text(encoding="utf-8"))
    assert data["provider"]["kyojin"]["options"]["baseURL"] == "http://localhost:8123/v1"
    assert data["provider"]["kyojin-anthropic"]["npm"] == "@ai-sdk/anthropic"
    assert data["provider"]["kyojin-anthropic"]["options"]["baseURL"] == "http://localhost:8123/v1"

    hy = tmp_path / "hermes.yaml"
    assert connect_mod.connect_main(build_parser().parse_args([
        "connect", "hermes", "--config", str(hy), "--write", "--url", "http://localhost:8124", "--ctx", "16384",
    ])) == 0
    text = hy.read_text(encoding="utf-8")
    assert "custom_providers:" in text and "context_length: 16384" in text
    assert "http://localhost:8124/v1" in text and "http://localhost:8124/v1/messages" in text

    # writing twice does not duplicate the provider entry
    connect_mod.connect_main(build_parser().parse_args([
        "connect", "hermes", "--config", str(hy), "--write", "--url", "http://localhost:8124", "--ctx", "16384",
    ]))
    assert hy.read_text(encoding="utf-8").count("name: Kyojin") == 1


@pytest.fixture
def served():
    """a stand-in for the server's GET /v1/models: served(entries) -> url"""
    import http.server
    import threading
    up = []

    def start(entries, status=200):
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps({"object": "list", "data": entries}).encode() if self.path == "/v1/models" else b"{}"
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        up.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"
    yield start
    for srv in up:
        srv.shutdown()
        srv.server_close()


DEAD = "http://127.0.0.1:9"        # nothing listens there


def _connect(target, path, *more):
    return main(["connect", target, "--config", str(path), "--write", *more])


def test_connect_learns_model_and_window_from_the_server(tmp_path, served, capsys):
    url = served([{"id": "pack-a", "max_model_len": 65536}])
    cl, oc, hy, cx = (tmp_path / n for n in ("c.json", "o.json", "h.yaml", "x.toml"))
    for target, path in (("claude", cl), ("opencode", oc), ("hermes", hy), ("codex", cx)):
        assert _connect(target, path, "--url", url) == 0
    env = json.loads(cl.read_text())["env"]
    assert {env[k] for k in connect_mod.CLAUDE_MODEL_VARS} == {"pack-a"} and env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "65536"
    data = json.loads(oc.read_text())
    assert data["model"] == "kyojin/pack-a"
    assert [p["models"]["pack-a"]["limit"] for p in data["provider"].values()] == [{"context": 65536, "output": 16384}] * 2
    assert "pack-a:" in hy.read_text() and "context_length: 65536" in hy.read_text()
    toml = tomllib.loads(cx.read_text())
    assert toml == {"model": "pack-a", "model_provider": "kyojin", "model_context_window": 65536,
                    "model_providers": {"kyojin": {"name": "Kyojin", "base_url": url + "/v1", "wire_api": "responses"}}}
    assert capsys.readouterr().err == ""


def test_connect_options_win_over_the_server(tmp_path, served, capsys):
    url, path = served([{"id": "pack-a", "max_model_len": 65536}]), tmp_path / "c.json"
    assert _connect("claude", path, "--url", url, "--model", "mine", "--ctx", "131072") == 0
    env = json.loads(path.read_text())["env"]
    assert env["ANTHROPIC_MODEL"] == "mine" and env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "131072"
    assert _connect("claude", path, "--url", url, "--ctx", "100000") == 0            # one option: the other still comes from the server
    env = json.loads(path.read_text())["env"]
    assert env["ANTHROPIC_MODEL"] == "pack-a" and env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "100000"
    assert _connect("claude", path, "--url", url, "--model", "mine") == 0
    env = json.loads(path.read_text())["env"]
    assert env["ANTHROPIC_MODEL"] == "mine" and env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "65536"
    assert "serves 'pack-a', not 'mine'" in capsys.readouterr().err


def test_connect_without_a_server_says_what_to_do(tmp_path, served, capsys):
    path = tmp_path / "c.json"
    assert _connect("claude", path, "--url", DEAD) == 0
    env, err = json.loads(path.read_text())["env"], capsys.readouterr().err
    assert env["ANTHROPIC_MODEL"] == "kyojin" and "CLAUDE_CODE_MAX_CONTEXT_TOKENS" not in env
    assert "no server answers" in err and "kyojin launch" in err and "--ctx" in err
    assert _connect("hermes", tmp_path / "h.yaml", "--url", DEAD) == 0
    assert "context_length: 32768" in (tmp_path / "h.yaml").read_text()
    for bad in (served([]), served([{"id": "x"}], status=404)):                      # something answers, but not a model list
        assert _connect("codex", tmp_path / "x.toml", "--url", bad) == 0
        assert "/v1/models" in capsys.readouterr().err


def test_connect_claude_warns_when_the_window_cannot_work(tmp_path, capsys):
    assert _connect("claude", tmp_path / "c.json", "--model", "m", "--ctx", "32768") == 0
    err = capsys.readouterr().err
    assert "without -c" in err and "65536" in err
    assert _connect("claude", tmp_path / "c.json", "--model", "claude-like", "--ctx", "65536") == 0
    assert "--model-id" in capsys.readouterr().err


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_version_is_the_package_s(capsys):
    with pytest.raises(SystemExit) as done:
        main(["--version"])
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert done.value.code == 0 and capsys.readouterr().out == f"kyojin {project['version']}\n"


@pytest.mark.skipif(os.name != "posix", reason="the launcher becomes the server on posix only")
def test_launch_notes_its_address_and_a_dry_run_does_not(tmp_path, monkeypatch, capsys):
    ran, port = [], _free_port()
    monkeypatch.setattr(launch_mod, "become", lambda cmd: ran.append(cmd))
    argv = ["launch", "--model", str(tmp_path), "--host", "0.0.0.0", "--port", str(port)]
    assert main([*argv, "--dry-run"]) == 0 and servers.launched() == []
    assert main(argv) == 0 and ran and servers.launched() == [f"http://localhost:{port}"]


@pytest.mark.skipif(os.name != "posix", reason="the launcher becomes the server on posix only")
def test_connect_finds_the_launched_server_on_its_port(tmp_path, monkeypatch, served, capsys):
    url = served([{"id": "model-on-another-port", "max_model_len": 131072}])
    monkeypatch.setattr(servers, "DEFAULT_URL", f"http://localhost:{_free_port()}")
    servers.record("127.0.0.1", int(url.rsplit(":", 1)[1]))
    assert main(["connect", "claude", "--config", str(tmp_path / "s.json")]) == 0
    out, err = capsys.readouterr()
    found = url.replace("127.0.0.1", "localhost")
    assert f"# OpenAI: {found}/v1" in out and "model-on-another-port" in out and f"using the server at {found}" in err


@pytest.mark.skipif(os.name != "posix", reason="the launcher becomes the server on posix only")
def test_connect_url_wins_over_the_note(tmp_path, served, capsys):
    launched, asked = served([{"id": "launched"}]), served([{"id": "asked-for"}])
    servers.record("127.0.0.1", int(launched.rsplit(":", 1)[1]))
    assert main(["connect", "claude", "--url", asked, "--config", str(tmp_path / "s.json")]) == 0
    out = capsys.readouterr().out
    assert "asked-for" in out and "launched" not in out


@pytest.mark.skipif(os.name != "posix", reason="the launcher becomes the server on posix only")
def test_connect_ignores_a_stopped_server_and_points_at_a_loading_one(tmp_path, monkeypatch, served, capsys):
    default, loading = served([{"id": "on-the-default-port"}]), _free_port()
    monkeypatch.setattr(servers, "DEFAULT_URL", default)
    gone = subprocess.Popen([sys.executable, "-c", ""])
    gone.wait()
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "server-1.json").write_text(json.dumps({"url": "http://localhost:1", "pid": gone.pid}))
    (tmp_path / "run" / "server-2.json").write_text("not json")
    argv = ["connect", "claude", "--config", str(tmp_path / "s.json")]
    assert servers.launched() == [] and main(argv) == 0 and "on-the-default-port" in capsys.readouterr().out
    servers.record("127.0.0.1", loading)                                    # alive, nothing listens yet
    assert main(argv) == 0 and "on-the-default-port" in capsys.readouterr().out  # a server that answers comes first
    monkeypatch.setattr(servers, "DEFAULT_URL", f"http://localhost:{_free_port()}")
    assert main(argv) == 0
    out, err = capsys.readouterr()
    assert f"# OpenAI: http://localhost:{loading}/v1" in out and "still starting" in err


@pytest.mark.skipif(os.name != "posix", reason="the launcher becomes the server on posix only")
def test_top_finds_the_launched_server_and_url_wins(monkeypatch, served, capsys):
    launched, asked, seen = served([{"id": "launched"}]), served([{"id": "asked-for"}]), []
    monkeypatch.setattr(servers, "DEFAULT_URL", f"http://localhost:{_free_port()}")
    servers.record("127.0.0.1", int(launched.rsplit(":", 1)[1]))
    client = lambda url, timeout: seen.append(url) or {}
    for more, base in (([], launched.replace("127.0.0.1", "localhost")), (["--url", asked], asked)):
        seen.clear()
        assert top_mod.top_main(build_parser().parse_args(["top", "--once", "--json", *more]), client=client) == 0
        assert seen == [base + "/health", base + "/v1/stats"]


@pytest.mark.parametrize("host, url", [("0.0.0.0", "http://localhost:81"), ("::", "http://localhost:81"), ("10.0.0.7", "http://10.0.0.7:81"),
                                       ("fe80::2", "http://[fe80::2]:81")])
def test_the_address_noted_for_a_host(host, url):
    assert servers.local_url(host, 81) == url


def test_connect_opencode_keeps_a_model_chosen_elsewhere(tmp_path):
    path = tmp_path / "o.json"
    path.write_text(json.dumps({"model": "other/x", "provider": {"other": {}}}))
    assert _connect("opencode", path, "--model", "a", "--ctx", "65536") == 0
    data = json.loads(path.read_text())
    assert data["model"] == "other/x" and set(data["provider"]) == {"other", "kyojin", "kyojin-anthropic"}


def test_connect_codex_keeps_settings_and_comments(tmp_path, capsys):
    path = tmp_path / "config.toml"
    path.write_text('# my notes\nmodel = "gpt-x"  # daily\napproval_policy = "on-request"\n\n[mcp_servers.docs]\ncommand = "npx"  # keep\n'
                    'env = { model = "inner" }\n\n[model_providers.other]\nbase_url = "http://o/v1"')
    before = tomllib.loads(path.read_text())
    assert _connect("codex", path, "--model", "a", "--ctx", "65536", "--url", "http://h:1", "--api-key", "k") == 0
    text = path.read_text()
    got = tomllib.loads(text)
    assert (got["model"], got["model_provider"], got["model_context_window"]) == ("a", "kyojin", 65536)
    assert got["model_providers"]["kyojin"]["experimental_bearer_token"] == "k"
    assert got["mcp_servers"] == before["mcp_servers"] and got["model_providers"]["other"] == before["model_providers"]["other"]
    assert "# my notes" in text and "# keep" in text and '# before kyojin connect: model = "gpt-x"  # daily' in text
    # again, for another model and address: updated in place, nothing twice, the first note still there
    assert _connect("codex", path, "--model", "b", "--ctx", "131072", "--url", "http://h:2") == 0
    text = path.read_text()
    got = tomllib.loads(text)
    assert (got["model"], got["model_context_window"], got["model_providers"]["kyojin"]["base_url"]) == ("b", 131072, "http://h:2/v1")
    assert text.count("[model_providers.kyojin]") == 1 and text.count("before kyojin connect") == 1


@pytest.mark.parametrize("text", ['model_providers = { other = { base_url = "x" } }\n', 'a = \n', 'x = """\nmodel = "in a string"\n"""\n'])
def test_connect_codex_leaves_a_config_it_cannot_merge(tmp_path, text, capsys):
    path = tmp_path / "config.toml"
    path.write_text(text)
    assert _connect("codex", path, "--model", "a", "--ctx", "65536") == 2
    assert path.read_text() == text and capsys.readouterr().err


def test_connect_hermes_refreshes_its_own_entry():
    existing = ("custom_providers:\n  - name: Kyojin\n    base_url: http://old:1/v1\n    extra: 1   # mine\n    models:\n      a:\n"
                "        context_length: 1000\n  - name: Other\n    base_url: http://o/v1\nz: 1\n")
    ep = connect_mod.endpoints("http://new:2")
    same = connect_mod.merge_hermes(existing, connect_mod.hermes_snippet(ep, "a", "none", 2000))
    assert same == existing.replace("http://old:1", "http://new:2").replace("1000", "2000")
    other = connect_mod.merge_hermes(existing, connect_mod.hermes_snippet(ep, "b", "none", 2000))
    assert "    models:\n      b:\n        context_length: 2000\n      a:\n        context_length: 1000\n" in other and "http://o/v1" in other


def test_connect_default_paths_follow_each_client(monkeypatch, tmp_path):
    for var in ("CLAUDE_CONFIG_DIR", "XDG_CONFIG_HOME", "CODEX_HOME", "HERMES_HOME"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    paths = {t: str(connect_mod.default_path(t).relative_to(tmp_path)) for t in ("claude", "opencode", "codex", "hermes")}
    assert paths == {"claude": ".claude/settings.json", "opencode": ".config/opencode/opencode.json", "codex": ".codex/config.toml",
                     "hermes": ".hermes/config.yaml"}
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "cx"))
    assert connect_mod.default_path("codex") == tmp_path / "cx" / "config.toml"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hm"))
    assert connect_mod.default_path("hermes") == tmp_path / "hm" / "config.yaml"


def test_connect_hermes_refuses_lossy_or_invalid_yaml_and_preserves_comments():
    """R5 #1: merge_hermes never silently drops earlier providers or raises ValueError."""
    import yaml
    ep = connect_mod.endpoints("http://localhost:8080")
    snip = connect_mod.hermes_snippet(ep, "kyojin", "none", 32768)
    commented = "model: a\ncustom_providers:   # my servers\n  - name: Mine\n    base_url: http://mine/v1\n"
    out = yaml.safe_load(connect_mod.merge_hermes(commented, snip))
    assert [p["name"] for p in out["custom_providers"]] == ["Mine", "Kyojin"] and out["model"] == "a"
    for bad in (
        "model: a\ncustom_providers: [{name: Mine, base_url: http://mine/v1}]\n",
        "model: a\ncustom_providers: null\n",
        'model: a\n"custom_providers":\n  - name: Mine\n    base_url: http://mine/v1\n',
        "model: [a\ncustom_providers:\n  - name: Mine\n",
    ):
        with pytest.raises(UxError):
            connect_mod.merge_hermes(bad, snip)


def test_top_reads_an_address_without_http():
    seen = []
    top_mod.fetch_sample("host:1/v1", client=lambda url, timeout: seen.append(url) or {})
    assert seen == ["http://host:1/health", "http://host:1/v1/stats"]


def test_top_without_a_server_says_what_to_do(capsys):
    assert main(["top", "--once", "--json", "--url", DEAD]) == 1
    assert "kyojin launch" in capsys.readouterr().err


def test_connect_hermes_inserts_into_existing_custom_providers():
    existing = "model: x\ncustom_providers:\n  - name: Other\n    base_url: http://example.invalid/v1\nother: 1\n"
    ep = connect_mod.endpoints("http://localhost:8080")
    snippet = connect_mod.hermes_snippet(ep, "kyojin", "none", 32768)
    merged = connect_mod.merge_hermes(existing, snippet)
    assert "name: Other" in merged and "name: Kyojin" in merged and merged.rstrip().endswith("other: 1")
    assert merged.count("custom_providers:") == 1


def test_top_render_and_delta(tmp_path):
    state = top_mod.TopState()
    h = {"model": "toy-model", "family": "toy", "ctx": 32768, "device": "mlx", "engine": "kyojin_core",
         "spec_enabled": True, "native": True}
    s = {"completion_tokens": 100, "prompt_tokens": 1000, "cached_tokens": 500, "requests": 2,
         "active_requests": 1, "spec_rounds": 10, "spec_accepted": 15, "spec_drafted": 20, "uptime_s": 65}
    first = top_mod.format_frame(h, s, state, now=100.0, width=120, color=False)
    assert "toy-model" in first and "kyojin_core" in first and "offline" not in first
    assert "\x1b" not in first
    assert "50%" in first and "2.50" in first  # cache reuse and tau = (15+10)/10
    s2 = dict(s, completion_tokens=160)
    second = top_mod.format_frame(h, s2, state, now=102.0, width=120, color=False)
    assert "30.0 tok/s" in second
    colored = top_mod.format_frame(h, s2, state, now=104.0, width=120, color=True)
    assert "\x1b[" in colored
    offline = top_mod.format_frame(None, None, state, width=120, color=False, error="connection refused")
    assert "offline" in offline and "connection refused" in offline


def test_top_shows_what_a_real_server_sends():
    """/health and /v1/stats of a real App over HTTP into `kyojin top`: a renamed or dropped key shows here (speculation, memory, context)"""
    import threading

    from kyojin_core.engine import warmup
    from kyojin_core.server.app import App
    from kyojin_core.server.engine import Engine
    from kyojin_core.server.http import make_server
    from tests.server.fakes import ByteTok, FakeFamily

    class Rt:                                                          # 24 GiB card, 12 in use
        accel, mem_info = lambda self: True, lambda self, device=None: (12 << 30, 24 << 30)
        active_bytes, cache_bytes, peak_bytes = lambda self: 12 << 30, lambda self: 0, lambda self: 12 << 30

    class Served(Engine):
        def __init__(self):
            self._init_admission()
            self.ctx, self._plan_ctx, self.nslots = 524288, 65536, 4

        def _status_extra(self):
            return warmup.mem_snapshot(Rt())

    app = App(Served(), ByteTok(), FakeFamily(), "toy-model", log=lambda *a: None)
    app.metrics.observe({"prompt_tokens": 1000, "cached_tokens": 500, "spec_rounds": 10, "draft_n": 20, "draft_n_accepted": 15}, 25)
    srv = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        h, s = top_mod.fetch_sample(f"http://127.0.0.1:{srv.server_address[1]}", timeout=30)
    finally:
        srv.shutdown()
        srv.server_close()
    assert (s["spec_rounds"], s["spec_accepted"], s["spec_drafted"]) == (10, 15, 20)
    assert (h["ctx"], h["plan_ctx"], h["total_memory_gb"]) == (524288, 65536, 24.0) and "kv_format" in h
    frame = top_mod.format_frame(h, s, top_mod.TopState(), now=100.0, width=120, color=False)
    assert "2.50" in frame and "rounds 10" in frame and "12.0 GB / 24.0 GB" in frame and "50%" in frame
    from kyojin_core.server.dashboard import DASHBOARD_HTML             # /ui reads the same payloads
    assert all(key in DASHBOARD_HTML for key in (b"h.kv_format", b"h.total_memory_gb", b"s.spec_rounds", b"s.spec_drafted"))


def test_top_run_once_uses_client_and_no_color(capsys):
    calls = []

    def fake_client(url, timeout=2.0):
        calls.append(url)
        if url.endswith("/health"):
            return {"model": "toy", "ctx": 8192, "device": "mlx"}
        return {"completion_tokens": 5, "uptime_s": 2}

    buf = open(os.devnull, "w")
    try:
        rc = top_mod.run_top("http://localhost:1/", once=True, color=False, width=100, client=fake_client, out=buf)
        assert rc == 0
    finally:
        buf.close()
    assert calls == ["http://localhost:1/health", "http://localhost:1/v1/stats"]


def test_cli_imports_without_backends_and_installers_are_valid():
    probe = ("import sys\n"
             "for m in ('torch', 'triton', 'mlx', 'mlx_lm', 'mlx_vlm', 'safetensors'):\n"
             "    sys.modules[m] = None\n"
             "import kyojin_core.cli, kyojin_core.__main__\n"
             "print('ok')\n")
    r = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]
    sh = ROOT / "install.sh"
    assert sh.is_file()
    assert subprocess.run(["sh", "-n", str(sh)], capture_output=True).returncode == 0
    env = {**os.environ, "KYOJIN_DRY_RUN": "1", "KYOJIN_PYTHON": sys.executable}
    r2 = subprocess.run(["sh", str(sh)], capture_output=True, text=True, timeout=20, env=env)
    assert r2.returncode == 0 and "[dry-run]" in r2.stdout and "kyojin-core" in r2.stdout


@pytest.mark.skipif(sys.platform != "darwin", reason="the stubs exist on macOS only")
def test_installer_on_a_mac_without_command_line_tools(tmp_path):
    """/usr/bin/git and /usr/bin/python3 are stubs there: neither is run, uv brings Python and the code comes as an archive"""
    stub = tmp_path / "xcode-select"
    stub.write_text("#!/bin/sh\nexit 2\n")
    stub.chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{tmp_path}:/usr/bin:/bin:/usr/sbin:/sbin", "KYOJIN_DRY_RUN": "1"}
    r = subprocess.run(["sh", str(ROOT / "install.sh")], capture_output=True, text=True, timeout=20, env=env)
    assert r.returncode == 0 and "uv installs 3.13" in r.stdout and ".tar.gz" in r.stdout and "git+" not in r.stdout
    r = subprocess.run(["sh", str(ROOT / "install.sh")], capture_output=True, text=True, timeout=20, env={**env, "KYOJIN_REPO_URL": "git+file:///x"})
    assert r.returncode == 1 and "needs git" in r.stderr


@pytest.mark.skipif(os.name == "nt", reason="install.sh is for macOS and Linux")
@pytest.mark.parametrize("pip_works", [True, False])
def test_installer_run_again_replaces_the_code(tmp_path, pip_works):
    """the version number does not change between two commits: without --force-reinstall pip keeps the old code and says all is well"""
    python, log = tmp_path / "home" / "venv" / "bin" / "python", tmp_path / "log"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/sh\necho "$@" >> "{log}"\n' + ("" if pip_works else 'case "$*" in *kyojin-core*) exit 1;; esac\n'))
    python.chmod(0o755)
    env = {**os.environ, "HOME": str(tmp_path), "KYOJIN_HOME": str(tmp_path / "home"), "KYOJIN_BIN_DIR": str(tmp_path / "bin"), "KYOJIN_DRY_RUN": "0",
           "KYOJIN_PYTHON": sys.executable, "KYOJIN_EXTRAS": "chat", "KYOJIN_REPO_URL": "https://example.invalid/k.tar.gz", "SHELL": "/bin/zsh",
           "KYOJIN_NO_UV": "1"}
    r = subprocess.run(["sh", str(ROOT / "install.sh")], capture_output=True, text=True, timeout=20, env=env)
    if pip_works:
        assert r.returncode == 0 and "--force-reinstall --no-deps kyojin-core[chat]" in log.read_text(), r.stderr
        assert ".zshrc" in r.stdout
    else:
        assert r.returncode == 1 and "run this again" in r.stderr and "Kyojin installed" not in r.stdout


def _planned(tmp_path, capsys, *argv):
    """the server command `kyojin launch` prints for a catalog model"""
    model = ModelSpec("tiny-test", "Tiny Test", "example/Tiny-Test", "Q4", ("cuda",), 1, 1, 99)
    args = build_parser().parse_args(["launch", "--dry-run", "--json", "--models-dir", str(tmp_path), *argv])
    assert launch_mod.launch_main(args, hw=Hardware("Linux", "x86_64", "CPU", "cuda", "vendor-b", 64, 24, False), catalog=[model]) == 0
    return json.loads(capsys.readouterr().out)["command"]


def test_launch_sets_a_context_only_when_asked(tmp_path, capsys):
    cmd = _planned(tmp_path, capsys)
    assert "-c" not in cmd and not any("ctx" in c for c in cmd)     # the server plans it from the model and the memory
    for flag in ("-c", "--ctx"):
        cmd = _planned(tmp_path, capsys, flag, "100000")
        assert cmd[cmd.index("-c") + 1] == "100000"


def test_no_catalog_entry_fixes_a_context():
    raw = json.loads((ROOT / "kyojin_core" / "ux" / "models.json").read_text(encoding="utf-8"))
    entries = raw["models"] if isinstance(raw, dict) else raw
    assert entries and not [m["id"] for m in entries if "ctx" in m]


def test_launch_forwards_server_options_as_typed(tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(launch_mod, "become", lambda cmd: ran.append(cmd))
    monkeypatch.setattr(launch_mod.os, "name", "posix")
    port = _free_port()
    assert main(["launch", "--model", str(tmp_path), "--no-warmup", "--k-bits", "4", "--port", str(port), "--default-temperature=0.2",
                 "--max-ctx", "9000", "--no-dflash"]) == 0
    cmd = ran[0]
    assert cmd[cmd.index("--port") + 1] == str(port)                              # launch's own options stay its own
    assert cmd[-7:] == ["--no-warmup", "--k-bits", "4", "--default-temperature=0.2", "--max-ctx", "9000", "--no-dflash"]
    assert "-c" not in cmd
    # launch itself does not abbreviate --no-download to --no-d
    parsed, extra = build_parser().parse_known_args(["launch", "--no-d"])
    assert not parsed.no_download and extra == ["--no-d"]


def test_r5_launch_rejects_bad_server_flag_before_download_and_no_gpu_msg(tmp_path, capsys):
    """R5 #6 & #7: bad server flags exit 2 before download (and server rejects prefix abbreviations like --no-spec); cpu backend names GPU drivers."""
    with pytest.raises(UxError, match="no supported GPU found"):
        select_model(Hardware("Linux", "x86_64", "CPU", "cpu", "vendor-b", 47.0, 0, False), load_catalog())
    model = ModelSpec("tiny-test", "Tiny Test", "example/Tiny-Test", "Q4", ("cuda",), 1, 1, 99)
    hw = Hardware("Linux", "x86_64", "Card", "cuda", "nvidia", 64, 24, False)
    for bad_flag in (["--contxt", "5"], ["--no-spec"]):
        args = build_parser().parse_args(["launch", "--models-dir", str(tmp_path)])
        args.server_args = bad_flag
        with pytest.raises(SystemExit) as ex:
            launch_mod.launch_main(args, hw=hw, catalog=[model], downloader=lambda *a, **k: pytest.fail("downloaded"), runner=lambda c: pytest.fail("ran"))
        assert ex.value.code == 2
        assert "unrecognized arguments" in capsys.readouterr().err


def test_r5_server_load_errors_and_ctrl_c_are_clean(tmp_path):
    """R5 #5: missing/unsupported pack exits with a single concise line (no traceback), and Ctrl-C exits 130."""
    from kyojin_core.server.__main__ import _run_load
    from kyojin_core.graph.spec import GraphError
    with pytest.raises(SystemExit) as ex:
        _run_load("/tmp/bad", lambda: (_ for _ in ()).throw(GraphError("unknown model_type 'foo'")))
    assert "cannot load /tmp/bad" in str(ex.value) and "SERVE_ANY_MODEL.md" in str(ex.value)
    with pytest.raises(SystemExit) as ex2:
        _run_load("/tmp/bad", lambda: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert ex2.value.code == 130


@pytest.mark.parametrize("argv", [["launch", "muse"], ["top", "--no-warmup"], ["connect", "claude", "--k-bits", "4"]])
def test_unknown_words_are_still_refused(argv, capsys):
    with pytest.raises(SystemExit) as exit_:
        main(argv)
    assert exit_.value.code == 2 and "unrecognized arguments" in capsys.readouterr().err
