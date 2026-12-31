"""A writer may pad every tensor to four dimensions (Unsloth's Muse Glimmer files: [6656, 256, 1, 1]). The shapes, and the row transforms that
count rows, are those of the same file without the padding; a real four-dimensional tensor keeps its shape."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from foreign_synth import write_gguf  # noqa: E402

from kyojin_core.weights import gguf_foreign as GX  # noqa: E402
from kyojin_core.weights.gguf import GgufFile  # noqa: E402
from kyojin_core.weights.tensor import Tensor  # noqa: E402

KV = {"general.architecture": "muse-glimmer", "muse-glimmer.attention.head_count": 4, "muse-glimmer.attention.head_count_kv": 2}


def _file(path, pad):
    def f32(*ne):
        return list(ne) + [1] * (4 - len(ne)) * pad, "F32", np.arange(int(np.prod(ne)), dtype=np.float32).view(np.uint8)
    write_gguf(path, KV, [("blk.0.attn_k.weight", *f32(32, 16)), ("blk.0.attn_q.weight", *f32(32, 32)), ("blk.0.attn_norm.weight", *f32(32)), ("v.conv.weight", *f32(2, 2, 3, 5))])
    return GgufFile(str(path))


def _rows(g, name):
    ti = g.tensors[name]
    t = Tensor(name, name, "f32", ti.shape, ti.nbytes, lambda: g.raw(name).reshape(ti.shape[0], -1))
    out = GX.transform(t, "muse-glimmer", KV)
    return tuple(out.shape), np.asarray(out.view()).tobytes()


def test_padded_dimensions_read_as_the_plain_file(tmp_path):
    plain, padded = _file(tmp_path / "a.gguf", 0), _file(tmp_path / "b.gguf", 1)
    assert {k: t.shape for k, t in padded.tensors.items()} == {k: t.shape for k, t in plain.tensors.items()}
    assert padded.tensors["blk.0.attn_norm.weight"].shape == (32,) and padded.tensors["v.conv.weight"].shape == (5, 3, 2, 2)
    for name in ("blk.0.attn_k.weight", "blk.0.attn_q.weight"):
        assert _rows(padded, name) == _rows(plain, name)
