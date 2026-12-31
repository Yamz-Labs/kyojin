"""A row table a checkpoint stores one tensor per layer (Hy4: four n-gram tables) reads as the one table the graph asks for."""
import json
import struct

import numpy as np
import pytest

from kyojin_core.weights import open_weights
from kyojin_core.weights.array_bind import RowTable
from kyojin_core.weights.pack_bind import NpRowTable

NAME = "model.layers.{}.engram_layer.multi_head_embedding.embedding.weight"
LAYERS, ROWS, K = (1, 11, 21, 31), (700, 811, 640, 933), 96


def _write(path, tensors):
    hdr, off = {}, 0
    for n, (dt, a) in tensors.items():
        hdr[n] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}
        off += a.nbytes
    h = json.dumps(hdr).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(a.tobytes() for _, a in tensors.values()))


@pytest.fixture
def pack(tmp_path):
    rng = np.random.default_rng(3)
    v = [(rng.standard_normal((n, K)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16) for n in ROWS]      # bf16 codes
    t = {NAME.format(L): ("BF16", a) for L, a in zip(LAYERS, v)}
    order = [NAME.format(L) for L in (21, 1, 31, 11)]                       # neither the file nor the order in it follows the layers
    _write(tmp_path / "a.safetensors", {n: t[n] for n in order[:3]})
    _write(tmp_path / "b.safetensors", {n: t[n] for n in order[3:]})
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash", "qk_nope_head_dim": 1, "v_head_dim": 1}))
    want = (np.concatenate(v).astype(np.uint32) << 16).view(np.float32)
    return open_weights(str(tmp_path), family="hy4"), want


def test_the_parts_are_one_table_in_layer_order(pack):
    ws, want = pack
    t = ws.get("engram.table.weight")
    assert ws.names() == ["engram.table.weight"] + [n for n in ws.names() if n.startswith("model.")]
    assert t.ssd and t.fmt == "bf16" and t.shape == (sum(ROWS), K) == want.shape and t.nbytes == want.size * 2
    with pytest.raises(ValueError, match="SSD-resident"):
        t.view()


@pytest.mark.parametrize("reader", ["mlx", "torch"])
@pytest.mark.parametrize("n", [16, 3000])
def test_rows_are_the_stored_values_across_the_parts(pack, reader, n):
    ws, want = pack
    ids = np.random.default_rng(n).integers(0, len(want), (n, 4))
    ids[0] = [0, ROWS[0] - 1, ROWS[0], len(want) - 1]                        # first and last row, and both sides of a cut
    if reader == "mlx":
        tb = NpRowTable(ws.get("engram.table.weight"))
        got = tb.rows_np(ids)
    else:
        pytest.importorskip("torch")
        from kyojin_core.backends.torch_weights_backend import KIT
        tb = KIT.bound(RowTable)(ws.get("engram.table.weight"))
        got = tb.rows(ids).numpy()
    tb.close()
    assert got.dtype == np.float32 and np.array_equal(got, want[ids])


def test_parts_of_another_width_are_refused(tmp_path):
    _write(tmp_path / "a.safetensors", {NAME.format(1): ("BF16", np.zeros((4, 96), np.uint16)), NAME.format(2): ("BF16", np.zeros((4, 64), np.uint16))})
    with pytest.raises(ValueError, match="differ in format or width"):
        open_weights(str(tmp_path), family="hy4")
