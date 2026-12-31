# SPDX-License-Identifier: MIT
import os
import pytest

pytest.importorskip("torch")

from kyojin_core import identity
from kyojin_core.backends.torch_kernels import CUDA as B, KERNEL_MODULES
from kyojin_core.ext import build as cbuild


def test_native_cuda_hybrid_kernels_registry(monkeypatch):
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    identity.clear_external()
    assert {"glue_loop_misc", "router_topk", "moe_gguf_experts", "attn_relbias_sink_pf"} <= set(KERNEL_MODULES)
    with pytest.raises(identity.NativeOnlyError):
        B._kern("nonexistent_external_kernel")
    assert identity.identity("cuda")["native"] is True


def test_cuda_build_arch_qualification_and_sm80_guard(monkeypatch, tmp_path):
    monkeypatch.setattr(cbuild, "kernels_dir", lambda vendor: str(tmp_path))
    monkeypatch.setattr(cbuild, "detect_arch", lambda vendor: "sm_86")
    assert cbuild.build_dir("cuda") == os.path.join(str(tmp_path), "_build", "sm_86")
    monkeypatch.setattr(cbuild, "detect_arch", lambda vendor: "sm_75")
    with pytest.raises(OSError, match="sm_80\\+"):
        cbuild.ensure_built("libmoe_gguf_experts_cuda.so")


def test_cuda_external_so_override_blocked_by_native_only(monkeypatch, tmp_path):
    fake_so = tmp_path / "ext_libmoe_gguf_experts_cuda.so"
    fake_so.write_bytes(b"ELF")
    monkeypatch.setattr(cbuild, "kernels_dir", lambda vendor: str(tmp_path))
    monkeypatch.setattr(cbuild, "detect_arch", lambda vendor: "sm_86")
    monkeypatch.setenv("INK2_SO", str(fake_so))
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    identity.clear_external()
    with pytest.raises(identity.NativeOnlyError):
        cbuild.lib_so_path("cuda", "libmoe_gguf_experts_cuda.so", "INK2_SO", auto_build=False)


def test_native_cuda_hybrid_kernels_import(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("KYOJIN_NATIVE_ONLY", "1")
    identity.clear_external()
    for name in sorted(KERNEL_MODULES):
        mod = B._kern(name)
        assert mod is not None
    assert identity.identity("cuda")["native"] is True
    assert identity.identity("cuda")["external_deps"] == []
