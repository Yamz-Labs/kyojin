"""server/env_scope.py: MLX-only env (backends/mlx_env.py) named at load on a torch backend (no silent no-op), and its list kept equal to what
mlx_engine.py reads."""
import re
from pathlib import Path
from types import SimpleNamespace as NS


def _gs(dr):
    return NS(disk_drafter=lambda: dr)

import pytest

from kyojin_core.backends import mlx_env
from kyojin_core.server import env_scope

ROOT = Path(__file__).resolve().parents[2] / "kyojin_core"


def test_notice_names_only_the_set_ones():
    assert env_scope.notice("TorchROCm", {"KYOJIN_SPEC": "1"}) is None
    line = env_scope.notice("TorchROCm", {"KYOJIN_MLX_CED_CHUNK": "1", "KYOJIN_MLX_CACHE_GB": "0", "KYOJIN_SPEC": "1"})
    assert line == "[kyojin] ignored on TorchROCm (MLX engine only): KYOJIN_MLX_CACHE_GB=0, KYOJIN_MLX_CED_CHUNK=1"
    assert env_scope.notice("TorchROCm", {"KYOJIN_MLX_CED_CHUNK": "0"})                                # set to anything: still ignored, still named


def test_declared_settings_of_another_backend_are_named_both_ways():
    """settings.Setting.on: a user setting one backend reads is named on every other one, the MLX server path included"""
    env = {"KYOJIN_MLX_BATCH": "0", "KYOJIN_PREFILL_BUDGET": "512", "KYOJIN_HIP_GRAPH": "0", "KYOJIN_SPEC": "1"}
    assert env_scope.notice("mlx", env, "mlx", "mlx") == "[kyojin] ignored on mlx (ROCM only): KYOJIN_HIP_GRAPH=0; (TORCH only): KYOJIN_PREFILL_BUDGET=512"
    assert env_scope.notice("Cuda", env, "torch", "cuda") == "[kyojin] ignored on Cuda (MLX engine only): KYOJIN_MLX_BATCH=0; (ROCM only): KYOJIN_HIP_GRAPH=0"
    assert env_scope.notice("Rocm", env, "torch", "rocm") == "[kyojin] ignored on Rocm (MLX engine only): KYOJIN_MLX_BATCH=0"


def test_the_mlx_server_prints_the_line(monkeypatch, capsys):
    from kyojin_core.server import __main__ as M
    from kyojin_core.server import mlx_meta

    class Stop(Exception):
        pass
    monkeypatch.setattr(mlx_meta, "load_meta", lambda *a, **k: (_ for _ in ()).throw(Stop()))
    monkeypatch.setenv("KYOJIN_PREFILL_BUDGET", "512")
    with pytest.raises(Stop):
        M.main_mlx(NS(model="/nonexistent", arch=None))
    assert "(TORCH only): KYOJIN_PREFILL_BUDGET=512" in capsys.readouterr().out


def test_list_matches_the_names_only_mlx_engine_reads():
    names = lambda p: set(re.findall(r"KYOJIN_[A-Z0-9_]+", p.read_text()))             # noqa: E731
    mlx_files = (
        ROOT / "server" / "mlx_engine.py",
        ROOT / "backends" / "mlx_memory.py",
        ROOT / "server" / "mlx_meta.py",
        ROOT / "backends" / "mlx_load.py",
        ROOT / "backends" / "mlx_state.py",
        ROOT / "backends" / "mlx_dsa_indexer.py",
        ROOT / "backends" / "mlx_runtime.py",
        ROOT / "weights" / "ids" / "traits.py",
    )
    mlx = set().union(*(names(p) for p in mlx_files if p.exists()))      # the MLX engine / drafter / Mistral 5 gdp read their own knobs
    skip_names = {p.name for p in mlx_files} | {"mlx_env.py", "env_scope.py", "v1_flags.py", "settings.py"}
    other = set()
    for p in ROOT.rglob("*.py"):
        if p.name not in skip_names and p.relative_to(ROOT).parts[:2] != ("ext", "mlx"):   # v1_flags SETS knobs, settings.py declares them, neither reads for an engine; ext/mlx is MLX-only code
            other |= names(p)
    assert set(mlx_env.ONLY) == mlx - other


def test_server_main_prints_the_line_on_a_torch_backend(monkeypatch, capsys):
    pytest.importorskip("torch")                     # runs torch code: skipped in the torch-less (MLX) venv
    from kyojin_core.chat import registry
    from kyojin_core.server import graph_engine

    class TorchROCm:
        pass

    class Stop(Exception):
        pass
    pk = NS(backend=TorchROCm(), config={}, family="x", tokenizer=None, model_type="hy4", tok_dir=None, graph=NS(states={}), profile_env=None, ablit_patches=None)
    monkeypatch.setattr(graph_engine, "load_pack", lambda *a, **k: pk)
    monkeypatch.setattr(registry, "get_family", lambda *a, **k: (_ for _ in ()).throw(Stop()))
    from kyojin_core.settings import SETTINGS
    for k in (*mlx_env.ONLY, *(s.name for s in SETTINGS.values() if s.on)):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KYOJIN_MLX_CED_CHUNK", "1")
    monkeypatch.delenv("KYOJIN_KV_BITS", raising=False)
    from kyojin_core.server.__main__ import main
    with pytest.raises(Stop):
        main(["--model", "/nonexistent", "--device", "cpu", "--port", "18319"])
    assert "[kyojin] ignored on TorchROCm (MLX engine only): KYOJIN_MLX_CED_CHUNK=1" in capsys.readouterr().out
    monkeypatch.delenv("KYOJIN_MLX_CED_CHUNK")
    with pytest.raises(Stop):
        main(["--model", "/nonexistent", "--device", "cpu", "--port", "18319"])
    assert "ignored on" not in capsys.readouterr().out


def test_drafter_label_names_the_bound_head():
    class PackMTPHead:
        pass

    class PackMTPDrafter:
        def __init__(self):
            self.m = PackMTPHead()

    class CopyDrafter:
        head = None
    assert env_scope.drafter_label(_gs(PackMTPDrafter())) == "PackMTPDrafter(PackMTPHead)"
    assert env_scope.drafter_label(_gs(CopyDrafter())) == "CopyDrafter"
    assert env_scope.drafter_label(_gs(None)) is None and env_scope.drafter_label(None) is None     # PlainDecode / no decoder yet


def test_drafter_label_never_takes_the_heads_truth_value():
    """a head whose bool() raises (a tensor / array) or is False (an empty nn.Module, __len__ 0) is still the bound head: /health must not
    break or skip it"""
    class Ambiguous:
        def __bool__(self):
            raise ValueError("The truth value of an array with more than one element is ambiguous")

    class EmptyModule:
        def __len__(self):
            return 0

    class Other:
        pass
    assert env_scope.drafter_label(_gs(NS(m=Ambiguous(), head=Other()))) == "SimpleNamespace(Ambiguous)"
    assert env_scope.drafter_label(_gs(NS(m=EmptyModule(), head=Other()))) == "SimpleNamespace(EmptyModule)"
    assert env_scope.drafter_label(_gs(NS(head=Ambiguous()))) == "SimpleNamespace(Ambiguous)"
