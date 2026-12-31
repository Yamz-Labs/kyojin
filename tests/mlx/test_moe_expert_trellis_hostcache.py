import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from kyojin_core.ext.mlx.moe import Stack


def test_expert_trellis_matches_device_reads():
    kt, nt, ks = 2, 8, [2, 3, 4]
    sizes = [kt * nt * 16 * k // 2 for k in ks]          # int32 words per expert (int16 count = kt*nt*16*k)
    off = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int32)
    words = mx.array(np.arange(int(off[-1]), dtype=np.int32))
    st = Stack(words, mx.array(off), mx.array(np.array(ks, dtype=np.int32)),
               mx.zeros((3, kt * 16)), mx.zeros((3, nt * 16)), kt, nt)
    for e, k in enumerate(ks):
        a, b = int(st.offset[e].item()), int(st.offset[e + 1].item())
        ref = st.words[a:b].view(mx.int16).reshape(kt, nt, 16 * int(st.k[e].item()))
        got = st.expert_trellis(e)
        assert got.shape == ref.shape and float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item()) == 0.0
