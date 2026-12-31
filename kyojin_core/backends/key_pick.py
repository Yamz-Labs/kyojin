# SPDX-License-Identifier: MIT
"""The launches around the scoring pass of a prompt's key selection, CUDA and ROCm (ext/csrc/key_pick.cu): fp16 copies and their error norms, the bound of each
row from a sample, and the exact pick out of the candidates, one block per row."""
from __future__ import annotations

import ctypes

import torch

from kyojin_core.backends.rocm.kernels import bind, launch

_LIB: list = []


def lib():
    """the library; None when it cannot be built here"""
    if not _LIB:
        try:
            from kyojin_core.ext.build import lib_so_path
            so = ctypes.CDLL(lib_so_path("rocm", "libkey_pick.so") if getattr(torch.version, "hip", None) else lib_so_path("cuda", "libkey_pick_cuda.so"))
            _LIB.append(bind(so, kp_norms_launch="PPPPPIIP", kp_bound_launch="PPPIIIP", kp_pick_launch="PPPPPPPPPPIIIIIP",
                             kp_score_launch="PPPPPPPPPPPPPPPIIIIIP"))
        except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as e:
            print(f"[kyojin] key selection of a prompt in one launch unavailable ({type(e).__name__}: {str(e)[:160]}): one launch per step", flush=True)
            _LIB.append(None)
    return _LIB[0]


def fp16_bounds(x, scale):
    """y = scale x, x [.., d] fp32, scale a device scalar -> (fp16(y), |y|, |y - fp16(y)|), the lengths over the last axis; a vector outside the fp16 range gives 0 and
    its whole length"""
    x, n = x.contiguous(), x.numel() // x.shape[-1]
    h = torch.empty(x.shape, dtype=torch.float16, device=x.device)
    size, err = (torch.empty(x.shape[:-1], dtype=torch.float32, device=x.device) for _ in range(2))
    launch(lib().kp_norms_launch, x, h, size, err, scale, x.shape[-1], n)
    return h, size, err


def scores(q, k, w, pos, ipos):
    """q [T, H, d], k [N, d] fp16, w [T, H] -> fp32 [T, N] from fp16 operands, fp32 sums, -inf where ipos[n] > pos[t]; None: no matrix kernel of this width here"""
    (T, H, d), N = q.shape, k.shape[0]
    out = torch.empty((T, N), dtype=torch.float32, device=q.device)
    rc = launch(lib().kp_score_launch, q, k, w.contiguous(), None, None, None, None, None, None, out, None, None, None, ipos.contiguous(), pos.contiguous(), H, d, T, N, N, soft=(-1,))
    return None if rc else out


def candidates(q, k, w, rows, keys, lo, nvis, cap: int):
    """`scores` that never reach memory: the keys whose exact score can be lo [T] or more, rows = (aq, bq) [T] and keys = (|k|, |k - fp16(k)|) [N] the terms of the
    rounding error (graph/tokidx_select._row_bounds) -> (ub, lb, ci [T, cap], cnt [T]: more than cap = some were dropped); None: no matrix kernel"""
    (T, H, d), N, dev = q.shape, k.shape[0], q.device
    ub, lb, ci = (torch.empty((T, cap), dtype=t, device=dev) for t in (torch.float32, torch.float32, torch.int32))
    cnt = torch.zeros(T, dtype=torch.int32, device=dev)
    rc = launch(lib().kp_score_launch, q, k, w.contiguous(), *rows, *keys, lo, nvis, ub, lb, ci, cnt, None, None, H, d, T, N, cap, soft=(-1,))
    return None if rc else (ub, lb, ci, cnt)


def bound(sc, nvis, K: int):
    """sc [T, m] the scores of the sampled keys (-inf: not seen), nvis int64 [T] the keys each row sees -> fp32 [T]: K keys score above it, 5 deviations sure"""
    lo = torch.empty(sc.shape[0], dtype=torch.float32, device=sc.device)
    launch(lib().kp_bound_launch, sc.contiguous(), nvis, lo, sc.shape[1], int(K), sc.shape[0])
    return lo


def pick(q, ik, w, ub, lb, ci, cnt, lo, nvis, K: int):
    """the K best visible keys of each row of q [T, H, d] by their exact fp32 scores over ik [N, d], equal scores to the earlier key -> int32 [T, K] ascending, -1
    past the last. ub / lb / ci [T, cap]: the cnt [T] candidates of the scoring pass, every key that can score lo [T] or more; a row they do not decide is ranked whole"""
    T, H, d = q.shape
    ids = torch.empty((T, K), dtype=torch.int32, device=q.device)
    launch(lib().kp_pick_launch, q.contiguous(), ik.contiguous(), w.contiguous(), ub, lb, ci, cnt, lo, nvis, ids, H, d, int(K), ub.shape[1], T)
    return ids
