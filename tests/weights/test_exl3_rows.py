"""EXL3 trellis rows (a quantised token embedding: `embed_tokens.trellis` [rows, words] + `.signs` [groups, 256]): the ring decode, the source's
`exl3_rows` tensor and its by-rows read."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.weights import exl3_rows as X
from kyojin_core.backends import torch_weights_backend as GT
from kyojin_core.backends.torch_weights_backend import RowTable, embed_table
from kyojin_core.weights.source import open_weights

from .synth import write_st


def _pack(states, scales, k):
    """the ring layout: word 0 = the scale's bits, then bit i*K.. = the low K bits of state i"""
    n, dim = states.shape
    low = states.astype(np.int64) & ((1 << k) - 1)
    bits = ((low[:, :, None] >> np.arange(k)) & 1).reshape(n, dim * k // 16, 16)
    words = (bits << np.arange(16)).sum(-1).astype(np.uint16).view(np.int16)
    return np.concatenate([scales.astype(np.float16).view(np.int16)[:, None], words], 1)


def _sylvester(n):
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(n)


def _rings(n_rows, groups, k, seed=0):
    """random tail-biting rings: state i = symbols i, i-1, ... (mod 256) stacked from bit 0 up"""
    rng = np.random.default_rng(seed)
    sym = rng.integers(0, 1 << k, (n_rows * groups, X.GROUP))
    st = np.zeros_like(sym)
    for j in range((15 + k) // k):
        st |= np.roll(sym, j, axis=1) << (j * k)
    st &= 0xFFFF
    sc = rng.uniform(0.5, 2.0, n_rows * groups).astype(np.float16)
    return st, sc, _pack(st, sc, k).reshape(n_rows, -1)


@pytest.mark.parametrize("k", [2, 4, 6])
def test_decode_is_codebook_times_scale_rotated_and_signed(k):
    n, groups = 3, 2
    st, sc, raw = _rings(n, groups, k)
    signs = np.where(np.random.default_rng(1).random((groups, X.GROUP)) < 0.5, -1.0, 1.0).astype(np.float16)
    got = GT.KIT.decode_rows(torch.from_numpy(raw), torch.from_numpy(signs)).numpy()
    cb = GT.KIT.codebook("cpu").float().numpy()
    ref = (cb[st] * sc.astype(np.float32)[:, None]) @ _sylvester(X.GROUP).T
    ref = ref.reshape(n, groups, X.GROUP) * signs.astype(np.float32)[None]
    assert got.shape == (n, groups * X.GROUP)
    assert np.allclose(got, ref.reshape(n, -1), atol=1e-4)


def test_qwen4_moe_packs_resolve_to_the_qwen4_exp_table():
    from kyojin_core.add.wire import family_for
    assert family_for("qwen4_moe") == family_for("qwen4_moe_text") == family_for("qwen4_exp") == "qwen38_flash"


def test_ring_bits_rejects_a_non_ring():
    assert X.ring_bits(97) == 6
    with pytest.raises(ValueError):
        X.ring_bits(98)


def test_source_reads_a_trellis_embedding_by_rows(tmp_path):
    n, groups, k = 5, 2, 6
    st, sc, raw = _rings(n, groups, k, seed=3)
    signs = np.ones((groups, X.GROUP), np.float16)
    f = str(tmp_path / "model.safetensors")
    write_st(f, {"model.embed_tokens.trellis": ("I16", raw.shape, raw.tobytes()),
                 "model.embed_tokens.signs": ("F16", signs.shape, signs.tobytes()),
                 "model.layers.0.mlp.down_proj.trellis": ("I16", (1, 1, 16), np.zeros(16, np.int16).tobytes()),
                 "model.layers.0.mlp.down_proj.suh": ("F16", (16,), np.ones(16, np.float16).tobytes()),
                 "model.layers.0.mlp.down_proj.svh": ("F16", (16,), np.ones(16, np.float16).tobytes())})
    ws = open_weights(f)
    t = ws.get("model.embed_tokens.weight")
    assert t.fmt == "exl3_rows" and t.shape == (n, groups * X.GROUP)
    full = GT.KIT.decode_rows(torch.from_numpy(raw), torch.from_numpy(signs))
    assert torch.allclose(RowTable(t).rows(np.array([4, 0, 4])), full[[4, 0, 4]])           # by rows from the file
    tab = embed_table(t, "cpu")
    assert isinstance(tab, GT.DeviceRows) and tab.shape == t.shape
    assert torch.allclose(tab[torch.tensor([[4, 0], [4, 1]])], full[[4, 0, 4, 1]].reshape(2, 2, -1))   # packed on the device, any index shape
    from kyojin_core.backends.torch_weights_backend import dense_or_raw
    assert isinstance(dense_or_raw(ws, "cpu")("model.embed_tokens.weight"), GT.DeviceRows)
    ws.close()


def test_ref_embed_gathers_a_device_rows_table(tmp_path):
    """TorchRef.embed indexes a bound DeviceRows like a dense table (no host gather, no re-binding)"""
    from kyojin_core.backends.torch_ref import TorchRef
    n, groups = 4, 1
    _, _, raw = _rings(n, groups, 4, seed=5)
    signs = np.ones((groups, X.GROUP), np.float16)
    f = str(tmp_path / "e.safetensors")
    write_st(f, {"embed_tokens.trellis": ("I16", raw.shape, raw.tobytes()), "embed_tokens.signs": ("F16", signs.shape, signs.tobytes()),
                 "l.trellis": ("I16", (1, 1, 16), np.zeros(16, np.int16).tobytes()), "l.suh": ("F16", (16,), np.ones(16, np.float16).tobytes()),
                 "l.svh": ("F16", (16,), np.ones(16, np.float16).tobytes())})
    ws = open_weights(f)
    tab = embed_table(ws.get("embed_tokens.weight"), "cpu")
    out = TorchRef("cpu").embed(torch.tensor([3, 1]), norm_eps=1e-6, table=tab)
    assert torch.allclose(out.float(), GT.KIT.decode_rows(torch.from_numpy(raw), torch.from_numpy(signs))[[3, 1]], atol=1e-2)
    ws.close()
