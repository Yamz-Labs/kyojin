# SPDX-License-Identifier: MIT
"""Regression checks for capability-routed backend dispatch (common_audit machine_branch == 0)."""
from __future__ import annotations

import types

import pytest

from kyojin_core.backends import caps, registry
from kyojin_core.server import v1_flags


def test_caps_profiles_expose_backend_capabilities() -> None:
    nv_gpu = caps._PROFILES[(False, True)]
    amd_gpu = caps._PROFILES[(True, True)]
    nv_cpu = caps._PROFILES[(False, False)]
    amd_cpu = caps._PROFILES[(True, False)]

    assert nv_gpu.exl3_moe_pf_wmma is True
    assert amd_gpu.exl3_moe_pf_wmma is True
    assert nv_cpu.exl3_moe_pf_wmma is True
    assert amd_cpu.exl3_moe_pf_wmma is False

    assert nv_gpu.host_stream_fn is True
    assert amd_gpu.host_stream_fn is False
    assert nv_cpu.host_stream_fn is False
    assert amd_cpu.host_stream_fn is False

    assert nv_gpu.draft_head_copy is False
    assert amd_gpu.draft_head_copy is True
    assert nv_cpu.draft_head_copy is False
    assert amd_cpu.draft_head_copy is False

    pytest.importorskip("torch")
    assert caps.of("mlx").host_stream_fn is False
    assert caps.of("cpu").host_stream_fn is False


def test_caps_build_and_current_dispatch() -> None:
    fake_nv = types.SimpleNamespace(
        version=types.SimpleNamespace(hip=None),
        cuda=types.SimpleNamespace(is_available=lambda: True),
    )
    fake_amd = types.SimpleNamespace(
        version=types.SimpleNamespace(hip="6.4.0"),
        cuda=types.SimpleNamespace(is_available=lambda: True),
    )
    fake_cpu = types.SimpleNamespace(
        version=types.SimpleNamespace(hip=None),
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    assert caps.build(fake_nv).exl3_moe_pf_wmma is True
    assert caps.build(fake_amd).exl3_moe_pf_wmma is True
    assert caps.current(fake_nv).accel is True
    assert caps.current(fake_amd).accel is True
    assert caps.current(fake_cpu).accel is False


def test_registry_kvwin_capability_and_v1_flags() -> None:
    assert registry.has("cuda", "kvwin") is True
    assert registry.has("rocm", "kvwin") is True
    assert registry.has("cpu", "kvwin") is True
    assert registry.has("mlx", "kvwin") is False
    assert registry.has("mlx:0", "kvwin") is False

    ns = types.SimpleNamespace(device="mlx", **{v1_flags.dest("--kvwin"): "4:128"})
    with pytest.raises(SystemExit, match="not supported in V2 on MLX"):
        v1_flags.apply(ns, environ={})


def test_caps_expandable_helpers_stay_exposed() -> None:
    """server/alloc.py calls both; a hand-merged caps.py must keep them (regression of the 0aea33e8c smoke crash)"""
    was = caps.expandable_active(env={})
    try:
        caps.expandable_set(True)
        assert caps.expandable_active(env={}) is True
        caps.expandable_set(False)
        assert caps.expandable_active(env={}) is False
        assert caps.expandable_active(env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}) is True
    finally:
        caps.expandable_set(was)
