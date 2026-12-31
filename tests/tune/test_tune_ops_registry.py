# SPDX-License-Identifier: MIT
"""Unit tests for kyojin_core.tune core and unified GEMM + decode-attention Op registry (CPU-only)."""
from __future__ import annotations

import json
import sys
import threading
import types

import pytest
pytest.importorskip("torch")

from kyojin_core import attn_dispatch, ext as kext, tune
from kyojin_core.backends import gemm_tune
from kyojin_core.ext import dense_tune
from kyojin_core.server import gemm_idle
from kyojin_core.tune import (
    OP_REGISTRY,
    Close,
    CpuBackend,
    Exact,
    Op,
    Store,
    Tuner,
    describe_ops,
    get_op,
    key_str,
    list_ops,
    ops as tune_ops,
)

EXPECTED_OPS = [
    "dense_gemm_idle",
    "tunableop_gemm",
    "dense_prefill_gemm",
    "decode_attn",
    "qsa_prefill",
    "mla_full_decode",
    "dsa_lat_gather_pf",
    "swa_prefill",
]


@pytest.fixture(autouse=True)
def _no_foreign_tuners(monkeypatch):
    """keys queued on the process tuners by earlier tests (GPU kernels, cold tune cache) are not this file's"""
    monkeypatch.setattr(tune, "_TUNERS", [])
    monkeypatch.setattr(tune, "_PROC", {})


class _FakeGemmExt:
    def __init__(self, n: int):
        self.n = n
        self.calls: list[int] = []

    def hgemm_tune_pending_count(self) -> int:
        return self.n

    def hgemm_tune_pending(self, k: int) -> int:
        self.calls.append(k)
        d = min(k, self.n)
        self.n -= d
        return d


# ------------------------------------------------------------------------------------------------ registry API
def test_registry_contains_all_four_ops_with_valid_specs():
    assert list_ops() == EXPECTED_OPS
    assert set(OP_REGISTRY.keys()) == set(EXPECTED_OPS)
    for name in EXPECTED_OPS:
        op = get_op(name)
        assert isinstance(op, Op)
        assert op.name == name
        assert op.version >= 1
        assert op.reference in op.variants
        assert len(op.variants) >= 2
        assert all(callable(fn) for fn in op.variants.values())
        assert callable(op.check)
        assert callable(op.make_inputs)


def test_get_op_unknown_raises_key_error():
    with pytest.raises(KeyError, match="unknown tune op"):
        get_op("nonexistent_op")


def test_describe_ops_is_json_serializable_and_complete():
    desc = describe_ops()
    assert list(desc.keys()) == EXPECTED_OPS
    encoded = json.dumps(desc)
    assert json.loads(encoded) == desc
    assert desc["dense_gemm_idle"]["source"] == "kyojin_core.server.gemm_idle"
    assert desc["tunableop_gemm"]["source"] == "kyojin_core.backends.gemm_tune"
    assert desc["dense_prefill_gemm"]["source"] == "kyojin_core.ext.dense_tune"
    assert desc["decode_attn"]["source"] == "kyojin_core.attn_dispatch"
    assert desc["qsa_prefill"]["source"] == "kyojin_core.backends.triton_qsa_op"
    assert desc["mla_full_decode"]["source"] == "kyojin_core.backends.kpool_mla_op"
    assert desc["dsa_lat_gather_pf"]["source"] == "kyojin_core.backends.triton_dsa_ops"
    assert desc["swa_prefill"]["source"] == "kyojin_core.backends.triton_dsa_ops"
    for name, info in desc.items():
        op = get_op(name)
        assert info["name"] == op.name
        assert info["version"] == op.version
        assert info["reference"] == op.reference
        assert info["variants"] == list(op.variants.keys())
        assert info["summary"]


# ------------------------------------------------------------------------------------------------ zero behavior change
def test_dense_gemm_idle_preserves_gemm_idle_behavior(monkeypatch):
    op = get_op("dense_gemm_idle")
    monkeypatch.setattr(kext, "_EXT", None, raising=False)
    assert tune_ops.dense_gemm_idle_pending() == gemm_idle.pending() == 0
    assert op.variants["idle"](*op.make_inputs((4096, 4096, 256))) == 0

    fake = _FakeGemmExt(2)
    monkeypatch.setattr(kext, "_EXT", fake, raising=False)
    assert tune_ops.dense_gemm_idle_pending() == 2
    assert op.variants["idle"](*op.make_inputs((4096, 4096, 256))) == 1
    assert fake.calls == [1] and gemm_idle.pending() == 1

    cv = threading.Condition()
    with cv:
        tune_ops.dense_gemm_idle_wait(cv, lambda: False, timeout=0.01)
    assert fake.n == 0 and fake.calls == [1, 1]


def test_tunableop_gemm_preserves_gemm_tune_behavior(monkeypatch, tmp_path):
    op = get_op("tunableop_gemm")
    monkeypatch.setitem(gemm_tune._state, "on", None)
    monkeypatch.setenv("KYOJIN_TUNABLE_FILE", str(tmp_path / "missing.csv"))
    monkeypatch.setenv("KYOJIN_TUNABLEOP", "1")
    assert tune_ops.tunableop_active() is gemm_tune.active() is False
    assert tune_ops.tunableop_resolve("gfx1151") == gemm_tune.resolve("gfx1151")

    seen_tokens: list[int] = []
    orig_scope = gemm_tune.prefill_scope

    def _spy_scope(n_tokens: int):
        seen_tokens.append(n_tokens)
        return orig_scope(n_tokens)

    monkeypatch.setattr(gemm_tune, "prefill_scope", _spy_scope)
    inputs = op.make_inputs((1024,))
    assert op.variants["prefill_scope"](*inputs) == [1024.0]
    assert seen_tokens == [1024]

    # Decode step (n_tokens=1) also delegates identically and stays no-op
    assert op.variants["prefill_scope"](*op.make_inputs((1,))) == [1.0]
    assert seen_tokens == [1024, 1]


def test_dense_prefill_gemm_preserves_dense_tune_behavior(monkeypatch, tmp_path):
    op = get_op("dense_prefill_gemm")
    monkeypatch.setenv("EXL3_DENSE_GEMM_TUNE_FILE", str(tmp_path / "tune.txt"))
    assert tune_ops.dense_prefill_tune_path() == dense_tune.tune_path()
    assert tune_ops.dense_prefill_seed_path() == dense_tune.seed_path()

    # On CPU / non-HIP (or torch-less MLX installs), both prime and seed_only are exact no-ops returning 0
    try:
        import torch
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
    except ImportError:
        pass
    assert op.variants["seeded_prime"](*op.make_inputs((512,))) == 0
    assert op.variants["seed_only"](*op.make_inputs((512,))) == 0
    assert tune_ops.dense_prefill_prime(1.0, max_class=512) == dense_tune.prime(1.0, max_class=512) == (0, 0.0)

    # Seed helper preserves exact dense_tune.seed merge semantics
    src = tmp_path / "seed.txt"
    dst = tmp_path / "cache" / "tune.txt"
    src.write_text("tag|g|exact1 512 256 256 1 0 3\n")
    assert tune_ops.dense_prefill_seed(src, dst) == 1 and dst.exists()


@pytest.mark.parametrize(
    "key,kwargs",
    [
        (("swa_pool_decode", 64, 512, 100, False, "cuda", True), dict(op="swa_pool_decode", heads=64, dim=512, n_pool=100, post_between=False, device="cuda", pool_dec_ext=True)),
        (("swa_pool_decode", 64, 512, 2000, False, "cuda", True), dict(op="swa_pool_decode", heads=64, dim=512, n_pool=2000, post_between=False, device="cuda", pool_dec_ext=True)),
        (("swa_pool_decode", 64, 512, 100, True, "cuda", True), dict(op="swa_pool_decode", heads=64, dim=512, n_pool=100, post_between=True, device="cuda", pool_dec_ext=True)),
        (("swa_pool_decode", 64, 512, 100, False, "cuda", False), dict(op="swa_pool_decode", heads=64, dim=512, n_pool=100, post_between=False, device="cuda", pool_dec_ext=False)),
        (("mla_decode", 64, 512, 0, True, "cpu", False), dict(op="mla_decode", heads=64, dim=512, n_pool=0, post_between=True, device="cpu", pool_dec_ext=False)),
        (("attn_gqa", 32, 128, 0, True, "cuda", False), dict(op="attn_gqa", heads=32, dim=128, n_pool=0, post_between=True, device="cuda", pool_dec_ext=False)),
    ],
)
def test_decode_attn_matches_attn_dispatch_identically(monkeypatch, key, kwargs):
    monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)
    op = get_op("decode_attn")
    expected = attn_dispatch.attn_impl(**kwargs)
    assert op.variants["auto"](*op.make_inputs(key)) == expected
    assert tune_ops.decode_attn_impl(**kwargs) == expected


def test_decode_attn_forced_env_and_helpers(monkeypatch):
    op = get_op("decode_attn")
    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "torch")
    key = ("mla_decode", 64, 512, 0, True, "cuda", False)
    assert op.variants["auto"](*op.make_inputs(key)) == attn_dispatch.attn_impl("mla_decode") == "torch"

    monkeypatch.setenv("KYOJIN_ATTN_IMPL", "triton")
    assert op.variants["auto"](*op.make_inputs(key)) == attn_dispatch.attn_impl("mla_decode") == "triton"

    monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)
    assert tune_ops.decode_attn_prefill_flash(512) is attn_dispatch.prefill_flash(512) is True
    assert tune_ops.decode_attn_prefill_flash(64) is attn_dispatch.prefill_flash(64) is False
    assert tune_ops.decode_attn_coverage() is attn_dispatch.COVERAGE


def test_decode_attn_applicable_variants():
    op = get_op("decode_attn")
    assert op.applicable(("mla_decode", 64, 512, 0, True, "cpu", False)) == ["auto", "torch"]
    assert op.applicable(("mla_decode", 64, 512, 0, True, "cuda", False)) == ["auto", "triton", "torch"]
    assert op.applicable(("swa_pool_decode", 64, 512, 100, False, "cuda", True)) == [
        "auto",
        "triton",
        "torch",
        "fused_pool",
    ]


# ------------------------------------------------------------------------------------------------ full CPU Tuner cycle
@pytest.mark.parametrize(
    "op_name,sample_key",
    [
        ("dense_gemm_idle", (4096, 4096, 256)),
        ("tunableop_gemm", (512,)),
        ("dense_prefill_gemm", (512,)),
        ("decode_attn", ("mla_decode", 64, 512, 0, True, "cpu", False)),
    ],
)
def test_full_cpu_tuner_cycle_and_persistence_roundtrip(monkeypatch, tmp_path, op_name, sample_key):
    monkeypatch.setattr(kext, "_EXT", None, raising=False)
    monkeypatch.setitem(gemm_tune._state, "on", None)
    monkeypatch.setenv("KYOJIN_TUNABLE_FILE", str(tmp_path / "none.csv"))
    monkeypatch.setenv("EXL3_DENSE_GEMM_TUNE", "0")
    monkeypatch.setenv("EXL3_DENSE_GEMM_TUNE_FILE", str(tmp_path / "dense_tune.txt"))
    monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)

    op = get_op(op_name)
    be = CpuBackend()
    user_dir = tmp_path / "user"
    seed_dir = tmp_path / "seed"
    store = Store(be.validators(), dir=str(user_dir), seed_dir=str(seed_dir))
    tuner = Tuner(be, store=store, mode="idle", reps=2, warm=1, rounds=2)

    # First pick returns reference and queues the key for idle tuning
    first_pick = tuner.pick(op, sample_key)
    assert first_pick == op.reference
    assert tuner.pending() == 1
    assert tuner.pick(op, sample_key) == op.reference
    assert tuner.pending() == 1  # deduplicated in queue

    # Idle step tunes the queued key and persists JSON to user_dir
    tuned_count = tuner.idle(10.0)
    assert tuned_count == 1
    assert tuner.pending() == 0

    persisted_path = user_dir / f"{op.name}.json"
    assert persisted_path.is_file()
    data = json.loads(persisted_path.read_text(encoding="utf-8"))
    assert data["validators"]["backend"] == "cpu"
    assert data["validators"]["op"] == op.name
    assert data["validators"]["op_version"] == str(op.version)
    k = key_str(sample_key)
    assert k in data["entries"]
    entry = data["entries"][k]
    assert entry["pick"] in op.variants
    assert op.reference in entry["ms"]
    assert entry["invalid"] == {}

    # Fresh tuner loads the persisted pick without queueing or re-timing
    fresh_store = Store(be.validators(), dir=str(user_dir), seed_dir=str(seed_dir))
    fresh = Tuner(be, store=fresh_store, mode="idle", reps=2, warm=1, rounds=2)
    assert fresh.pick(op, sample_key) == entry["pick"]
    assert fresh.pending() == 0
    assert fresh.lookup(op, sample_key) == entry["pick"]


def test_decode_attn_tuner_rejects_mismatched_variants_preserving_pick(monkeypatch, tmp_path):
    monkeypatch.delenv("KYOJIN_ATTN_IMPL", raising=False)
    op = get_op("decode_attn")
    be = CpuBackend()
    store = Store(be.validators(), dir=str(tmp_path / "user"), seed_dir="")

    # Make "torch" artificially fastest; check must still reject it when auto picks "triton" or "ds41_hip"
    times = {
        op.variants["auto"]: 2.0,
        op.variants["triton"]: 1.0,
        op.variants["torch"]: 0.1,
        op.variants["fused_pool"]: 0.5,
    }
    tuner = Tuner(be, store=store, mode="first", rounds=1, timer=lambda fn, _inputs: times[fn])

    key_triton = ("mla_decode", 64, 512, 0, True, "cuda", False)
    ent_triton = tuner.tune(op, key_triton)
    assert ent_triton["pick"] == "triton"
    assert ent_triton["invalid"] == {"torch": "check"}
    assert op.variants[ent_triton["pick"]](*op.make_inputs(key_triton)) == "triton"

    key_pool = ("swa_pool_decode", 64, 512, 100, False, "cuda", True)
    ent_pool = tuner.tune(op, key_pool)
    assert ent_pool["pick"] == "fused_pool"
    assert ent_pool["invalid"] == {"triton": "check", "torch": "check"}
    assert op.variants[ent_pool["pick"]](*op.make_inputs(key_pool)) == attn_dispatch.attn_impl(
        "swa_pool_decode", heads=64, dim=512, n_pool=100, post_between=False, device="cuda", pool_dec_ext=True
    )


def test_dense_gemm_idle_tuner_rejects_passthrough_when_keys_pending(monkeypatch, tmp_path):
    fake = _FakeGemmExt(5)
    monkeypatch.setattr(kext, "_EXT", fake, raising=False)
    op = get_op("dense_gemm_idle")
    be = CpuBackend()
    store = Store(be.validators(), dir=str(tmp_path / "user"), seed_dir="")
    times = {op.variants["idle"]: 2.0, op.variants["passthrough"]: 0.1}
    tuner = Tuner(be, store=store, mode="first", rounds=1, timer=lambda fn, _inputs: times[fn])

    ent = tuner.tune(op, (4096, 4096, 256))
    assert ent["pick"] == "idle"
    assert ent["invalid"] == {"passthrough": "check"}


def test_tune_idle_all_and_validity_helpers(tmp_path):
    be = CpuBackend()
    assert Exact()(be, [1, 2], [1, 2]) and not Exact()(be, [1, 2], [1, 3])
    assert Close(0.0, 1e-2)(be, [100.0, 1.0], [100.5, 1.0])
    assert not Close(0.0, 1e-3)(be, [100.0, 1.0], [100.5, 1.0])

    store = Store(be.validators(), dir=str(tmp_path / "user"), seed_dir="")
    tuner = tune.register(Tuner(be, store=store, mode="idle", reps=1, warm=0, rounds=1))
    try:
        op = get_op("tunableop_gemm")
        assert tuner.pick(op, (256,)) == op.reference
        assert tune.pending() >= 1
        assert tune.idle_all(10.0) >= 1
        assert tuner.pending() == 0
    finally:
        tune._TUNERS[:] = [t for t in tune._TUNERS if t is not tuner]


def test_torch_backend_validators_cpu_and_arch_fallback(monkeypatch):
    fake_device_cls = lambda d: types.SimpleNamespace(type=str(d).split(":")[0])
    fake_props = types.SimpleNamespace(major=8, minor=6, name="FakeGPU")
    fake_torch = types.SimpleNamespace(
        __version__="2.9.0-test",
        device=fake_device_cls,
        version=types.SimpleNamespace(hip=None, cuda="12.8"),
        cuda=types.SimpleNamespace(
            is_available=lambda: False,
            get_device_properties=lambda _dev: fake_props,
            synchronize=lambda _dev: None,
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    tb_cpu = tune.torch_backend("cpu")
    vals_cpu = tb_cpu.validators()
    assert vals_cpu["backend"] == "cpu" and vals_cpu["torch"] == "2.9.0-test" and "arch" in vals_cpu

    tb_gpu = tune.torch_backend("cuda:0")
    vals_gpu = tb_gpu.validators()
    assert vals_gpu["arch"] == "sm_86" and vals_gpu["device"] == "FakeGPU" and vals_gpu["runtime"] == "12.8"


def test_lazy_ops_export_avoids_circular_imports():
    import os
    import subprocess

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    env = dict(os.environ, PYTHONPATH=repo_root)
    op_mods = (
        "kyojin_core.backends.triton_qsa_op",
        "kyojin_core.backends.kpool_mla_op",
        "kyojin_core.backends.triton_dsa_ops",
    )
    snippets = [
        f"import {', '.join(op_mods)}; from kyojin_core.tune import OP_REGISTRY; assert len(OP_REGISTRY) == {len(EXPECTED_OPS)}",
        f"from kyojin_core.tune import OP_REGISTRY; assert len(OP_REGISTRY) == {len(EXPECTED_OPS)}",
        *[f"import {mod}" for mod in op_mods],
    ]
    for code in snippets:
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"failed ({code}):\n{proc.stderr}"
