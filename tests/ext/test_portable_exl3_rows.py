"""portable_exl3_rows: gather + decode of EXL3 trellis embedding rows in one launch == the torch chain (weights/exl3_rows.decode_rows), bitwise.
The CPU test replays the kernel body (same index math, same fp32 operand order) in python; the GPU test runs the real ext when it is built."""
import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.weights import exl3_rows as XR
from kyojin_core.backends import torch_weights_backend as GT


def _packed(n, groups, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    pw = 1 + 256 * k // 16
    raw = torch.randint(-32768, 32768, (n, groups * pw), generator=g, dtype=torch.int32).to(torch.int16)
    for r in range(n):                                            # finite fp16 scales (word 0 of each ring)
        for gg in range(groups):
            raw[r, gg * pw] = torch.tensor([0.01 * (1 + r + gg)], dtype=torch.float16).view(torch.int16)[0]
    signs = (torch.randint(0, 2, (groups, 256), generator=g).float() * 2 - 1)
    return raw, signs


def _kernel_mirror(packed, ids, cb, signs, groups, pw, k):
    out = torch.empty(len(ids), groups * 256, dtype=torch.float32)
    sw = pw - 1
    for ri, rid in enumerate(ids.tolist()):
        for g in range(groups):
            ring = packed[rid, g * pw:(g + 1) * pw].to(torch.int64) & 0xFFFF
            stream = ring[1:]
            scale = ring[:1].to(torch.int16).view(torch.float16).float()[0]

            def sym(p):
                bit = p * k
                wi = bit >> 4
                win = int(stream[wi]) | (int(stream[(wi + 1) % sw]) << 16)
                return (win >> (bit & 15)) & ((1 << k) - 1)
            sh = torch.empty(256)
            for i in range(256):
                st = 0
                for j in range((15 + k) // k):
                    st |= sym((i + 256 - j) & 255) << (j * k)
                sh[i] = cb[st & 0xFFFF].float() * scale
            h = 1
            while h < 256:
                nx = torch.empty(256)
                for i in range(256):
                    a, b = sh[i], sh[i ^ h]
                    nx[i] = a + b if (i & h) == 0 else b - a
                sh = nx
                h <<= 1
            out[ri, g * 256:(g + 1) * 256] = (sh * 0.0625) * signs[g]
    return out


@pytest.mark.parametrize("k", [2, 3, 4])
def test_kernel_mirror_matches_torch_chain(k):
    groups, n = 2, 3
    raw, signs = _packed(n, groups, k)
    ids = torch.tensor([2, 0, 2])
    pw = 1 + 256 * k // 16
    cb = GT.KIT.codebook("cpu")
    want = GT.KIT.decode_rows(raw[ids], signs)
    got = _kernel_mirror(raw, ids, cb, signs, groups, pw, k)
    assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU + the built ext")
@pytest.mark.parametrize("k", [2, 3, 4])
def test_gpu_kernel_bitwise(k):
    from kyojin_core.ext import portable_glue
    groups, n = 8, 5
    raw, signs = _packed(n, groups, k, seed=k)
    ids = torch.tensor([4, 0, 4, 1, 3, 3], device="cuda")
    cb = GT.KIT.codebook("cuda")
    y = portable_glue.try_portable_exl3_rows(raw.cuda(), ids, cb, signs.cuda())
    if y is None:
        pytest.skip("ext without portable_exl3_rows")
    want = GT.KIT.decode_rows(raw.cuda()[ids], signs.cuda())
    assert torch.equal(y, want)
