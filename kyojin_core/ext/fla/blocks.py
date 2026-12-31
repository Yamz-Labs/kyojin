# SPDX-License-Identifier: MIT
# Row and block helpers shared by the GDN and KDA chunk kernels (parts from flash-linear-attention, MIT: see LICENSE).
# Triton inlines them: each kernel keeps the instruction stream it had with the code written out.

import triton
import triton.language as tl
from .utils import IS_TF32_SUPPORTED

# tf32 keeps the precision of the matrix inverse wherever the device has it
SOLVE_PRECISION = tl.constexpr('tf32') if IS_TF32_SUPPORTED else tl.constexpr('ieee')


@triton.jit
def exp2(x):
    return tl.math.exp2(x.to(tl.float32))


@triton.jit
def fsub_row(b_a, r, b_Ai, o_i):
    """one forward-substitution row of a unit-lower block: b_a (row r of -A) enters as row r of the inverse b_Ai"""
    b_a = tl.where(o_i < r, b_a, 0.)
    b_a += tl.sum(b_a[:, None] * b_Ai, 0)
    return tl.where((o_i == r)[:, None], b_a, b_Ai)


@triton.jit
def finish_inverse_4x4(A, o_c0, o_c1, o_c2, o_c3, m_c0, m_c1, m_c2, m_c3,
                       b_Ai00, b_Ai11, b_Ai22, b_Ai33, b_A10, b_A20, b_A21, b_A30, b_A31, b_A32,
                       HV: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):
    """(I + A)^-1 of a chunk from the forward-substituted diagonal blocks (unit diagonal not yet added) and the off-diagonal blocks of A:
    block merge, then the lower block triangle stored in rows o_c* of A [.., T, HV, BT]"""
    o_i = tl.arange(0, BC)
    m_I = o_i[:, None] == o_i[None, :]
    b_Ai00 += m_I
    b_Ai11 += m_I
    b_Ai22 += m_I
    b_Ai33 += m_I
    P: tl.constexpr = SOLVE_PRECISION
    b_Ai10 = -tl.dot(tl.dot(b_Ai11, b_A10, input_precision=P), b_Ai00, input_precision=P)
    b_Ai21 = -tl.dot(tl.dot(b_Ai22, b_A21, input_precision=P), b_Ai11, input_precision=P)
    b_Ai32 = -tl.dot(tl.dot(b_Ai33, b_A32, input_precision=P), b_Ai22, input_precision=P)
    b_Ai20 = -tl.dot(b_Ai22, tl.dot(b_A20, b_Ai00, input_precision=P) +
                     tl.dot(b_A21, b_Ai10, input_precision=P), input_precision=P)
    b_Ai31 = -tl.dot(b_Ai33, tl.dot(b_A31, b_Ai11, input_precision=P) +
                     tl.dot(b_A32, b_Ai21, input_precision=P), input_precision=P)
    b_Ai30 = -tl.dot(b_Ai33, tl.dot(b_A30, b_Ai00, input_precision=P) +
                     tl.dot(b_A31, b_Ai10, input_precision=P) +
                     tl.dot(b_A32, b_Ai20, input_precision=P), input_precision=P)
    ty = A.dtype.element_ty
    p0 = A + o_c0[:, None] * (HV*BT) + o_i[None, :]
    p1 = A + o_c1[:, None] * (HV*BT) + o_i[None, :]
    p2 = A + o_c2[:, None] * (HV*BT) + o_i[None, :]
    p3 = A + o_c3[:, None] * (HV*BT) + o_i[None, :]
    tl.store(p0, b_Ai00.to(ty), mask=m_c0[:, None])
    tl.store(p1, b_Ai10.to(ty), mask=m_c1[:, None])
    tl.store(p1 + BC, b_Ai11.to(ty), mask=m_c1[:, None])
    tl.store(p2, b_Ai20.to(ty), mask=m_c2[:, None])
    tl.store(p2 + BC, b_Ai21.to(ty), mask=m_c2[:, None])
    tl.store(p2 + 2*BC, b_Ai22.to(ty), mask=m_c2[:, None])
    tl.store(p3, b_Ai30.to(ty), mask=m_c3[:, None])
    tl.store(p3 + BC, b_Ai31.to(ty), mask=m_c3[:, None])
    tl.store(p3 + 2*BC, b_Ai32.to(ty), mask=m_c3[:, None])
    tl.store(p3 + 3*BC, b_Ai33.to(ty), mask=m_c3[:, None])
