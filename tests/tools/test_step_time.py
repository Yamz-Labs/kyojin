# SPDX-License-Identifier: MIT
"""tools/step_time: the split of a served step into busy, gaps and host time, and which launches are not on a kernel of ours."""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("step_time", os.path.join(ROOT, "tools", "step_time.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
COPY = "void at::native::vectorized_elementwise_kernel<4, at::native::float16_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(float)#1}>"


def test_overlapping_kernels_are_busy_once():
    assert S.busy_span([(0, 10, "a"), (5, 12, "b"), (20, 21, "c")]) == (13, 21)
    assert S.busy_span([]) == (0.0, 0.0)


@pytest.mark.parametrize("wall, gaps, host", [(0.1, 0.06, 0.02), (0.05, 0.03, 0.0)])
def test_the_three_parts_add_up_to_the_untraced_step(wall, gaps, host):
    """the traced span is 80 us with 20 busy: a tracer that stretched the gaps never makes the parts exceed the wall"""
    r = S.summary(wall, [[(0, 10, "x"), (70, 80, COPY)]] * 3)
    assert r["busy_ms"] == pytest.approx(0.02) and r["gaps_ms"] == pytest.approx(gaps) and r["host_ms"] == pytest.approx(host)
    assert r["busy_ms"] + r["gaps_ms"] + r["host_ms"] == pytest.approx(wall)
    assert r["launches"] == 2 and [k["per_step"] for k in r["kernels"]] == [1, 1]


def test_framework_kernels_are_told_from_ours():
    assert S.foreign(COPY) and S.foreign("__amd_rocclr_copyBuffer") and not S.foreign("void router_k<2, 4>(float const*)")
    assert S.foreign("affine_qmv_float16_t", True) and not S.foreign("custom_kernel_fp4_gemv", True)
    assert S.short(COPY) == "torch float16_copy"


@pytest.mark.parametrize("name, want", [("void rh_head_bf16<1, 8>(float const*)", "head"), ("_up_gemv2", "experts"), ("_stream_read_k", "mixing"), ("_lnorm_k", "norm"), ("fproj(Params)", "products"),
                                        ("exl3dec::moe_gu_kernel<8, 1>", "experts"), (COPY, "copy/cast"), ("_gqa_split_kernel", "attention"), ("zzz", "other")])
def test_the_operation_of_a_kernel(name, want):
    assert S.klass(name) == want


def test_longest_gap_first():
    assert [g for g, *_ in S.big_gaps([(0, 1, "a"), (3, 4, "b"), (14, 15, "c")])] == [10, 2]
