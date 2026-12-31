"""EXL3 trellis rows on MLX (CPU): the packed embedding table and the n-gram table split in shards bind on the MLX provider, their rows are those of the
torch decode bit for bit, and a compiled step takes the rings as program inputs."""
import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")

from kyojin_core.backends import torch_weights_backend as TW  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from kyojin_core.weights import residency  # noqa: E402
from kyojin_core.weights.source import open_weights  # noqa: E402
from tests.backends import test_mlx_ple_batch_compile as PLE  # noqa: E402
from tests.weights.synth import write_st  # noqa: E402
from tests.weights.test_exl3_rows import _rings  # noqa: E402

N, GROUPS, K = 7, 2, 6
NGRAM = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    old = mx.default_device()
    mx.set_default_device(mx.cpu)
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp32")
    yield
    mx.set_default_device(old)


def _pack(tmp_path):
    """an EXL3 pack: a trellis-row embedding, an n-gram table in 3 shards of 4 rows -> (source, embedding words, signs, n-gram words)"""
    _, _, raw = _rings(N, GROUPS, K, seed=3)
    signs = np.where(np.random.default_rng(1).random((GROUPS, 256)) < 0.5, -1.0, 1.0).astype(np.float16)
    grams = np.random.default_rng(2).integers(-3000, 3000, (12, 65), dtype=np.int16)
    ts = {"model.language_model.embed_tokens.trellis": ("I16", raw.shape, raw.tobytes()),
          "model.language_model.embed_tokens.signs": ("F16", signs.shape, signs.tobytes())}
    ts.update({f"{NGRAM}shard_{i}.trellis": ("I16", (4, 65), grams[4 * i:4 * i + 4].tobytes()) for i in range(3)})
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    write_st(str(tmp_path / "model.safetensors"), ts)
    return open_weights(str(tmp_path), family="qwen38_flash"), raw, signs, grams


def _bits(x):
    return np.array(x).view(np.uint32)


def test_embedding_rows_are_the_torch_rows_bit_for_bit(tmp_path):
    ws, raw, signs, _ = _pack(tmp_path)
    W = MlxPackWeights(ws)
    table = W("embed.weight")
    assert W.bound["embed.weight"] == "rows-exl3" and table.shape == (N, GROUPS * 256)
    want = TW.KIT.decode_rows(torch.from_numpy(raw), torch.from_numpy(signs)).numpy()
    W.release_source()
    W.close()
    ws.close()                                                        # the table holds its own copy
    for ids in ([[6, 0, 6], [3, 3, 1]], [[5]], list(range(N))[::-1]):      # repeated, out of order, one row, the whole table reversed
        ix = mx.array(ids, dtype=mx.int32)
        for got in (table[ix], mx.compile(lambda i: table[i])(ix)):
            assert got.dtype == mx.float32 and got.shape == (*ix.shape, GROUPS * 256)
            assert np.array_equal(_bits(got), want[np.asarray(ids)].view(np.uint32))


def test_the_embedding_stays_packed(tmp_path):
    ws, raw, signs, _ = _pack(tmp_path)
    table = MlxPackWeights(ws)("embed.weight")
    assert sum(a.nbytes for a in table.arrays()) == raw.nbytes + 2 * signs.nbytes          # the stored words + fp32 signs
    assert not hasattr(table, "rows") and table.traces                                     # no host read: a compiled step and drafter take it
    ws.close()


def test_the_embed_block_reads_the_table(tmp_path):
    from kyojin_core.backends.mlx import MLXBackend
    ws, raw, signs, _ = _pack(tmp_path)
    table = MlxPackWeights(ws)("embed.weight")
    want = TW.KIT.decode_rows(torch.from_numpy(raw), torch.from_numpy(signs)).numpy()
    for ids in ([4, 1, 4], mx.array([4, 1, 4])):
        got = MLXBackend().embed(ids, norm_eps=0.0, table=table)
        assert np.array_equal(np.array(got.astype(mx.float32)), want[[4, 1, 4]])
    ws.close()


def test_a_table_split_in_shards_binds_as_disk_rows(tmp_path):
    ws, raw, signs, grams = _pack(tmp_path)
    W = MlxPackWeights(ws)
    name = "layers.1.engram.ngram.table"
    table = W(name)
    assert table is not None and W.bound[name] == "ssd-rows-3" and W(name) is table
    ids = np.array([11, 0, 5, 5, 3])
    assert np.array_equal(np.ascontiguousarray(table.read(ids)["weight"]).view(np.int16), grams[ids])
    assert residency.device_bytes(ws, W.names(), {name}) == raw.nbytes                     # the shards are not memory to wait for
    table.close()
    ws.close()


class _RingTable:
    """rows as an SsdRowTable gives them: the stored bytes"""

    def __init__(self, a):
        self.a = a

    def read(self, ids):
        return {"weight": self.a[np.asarray(ids).reshape(-1)].view(np.uint8)}


def _ring_weights():
    rs = np.random.default_rng(5)
    scale = rs.uniform(0.05, 0.2, (128, 1)).astype(np.float16).view(np.int16)
    words = rs.integers(-32768, 32768, (128, 1), dtype=np.int16)                          # row dim 4 at 4 bits: one stream word
    W = PLE._weights()
    W["ple.table"] = _RingTable(np.concatenate([scale, words], 1))
    W["ple.head_bias"] = mx.array(rs.normal(0, 0.3, (PLE.NH, PLE.RD)).astype(np.float16))
    return W


def test_a_compiled_step_decodes_ring_rows_with_their_head_bias():
    W = _ring_weights()
    ref, st = PLE._lanes(W)
    ref.compile = False
    for s in (ref, st):
        s.prefill([3, 7, 11])
    for ids in ([21], [22], [5, 6, 7]):
        want, got = ref.step(ids, rows="all"), st.step(ids, rows="all")
        np.testing.assert_allclose(np.array(got), np.array(want), rtol=1e-4, atol=1e-5)
    assert st.progs and not st._eager_progs                                                # really compiled, not the eager fallback


def test_a_compiled_batch_decodes_ring_rows(monkeypatch):
    import kyojin_core.backends.mlx_batch_decode as BD
    W = _ring_weights()
    monkeypatch.setattr(BD.ROUNDS, "COMPILE", True)
    monkeypatch.setattr(BD.ROUNDS, "COMPILE_AFTER", 0)
    for d in (BD.ROUNDS._PROGS, BD.ROUNDS._SEEN, BD.ROUNDS._SPEED, BD.ROUNDS._NO_COMPILE):
        d.clear()
    ref, lanes = PLE._lanes(W), PLE._lanes(W)
    for s in ref:
        s.compile = False
    for s in ref + lanes:
        s.prefill([3, 7, 11])
    for toks in ([21, 22], [9, 40]):
        a_ref, l_ref = BD.batch_step(ref, toks)
        a, lg = BD.batch_step(lanes, toks)
        assert a.tolist() == a_ref.tolist()
        np.testing.assert_allclose(np.array(lg), np.array(l_ref), rtol=1e-4, atol=1e-5)
    assert len(BD.ROUNDS._PROGS) == 1 and not BD.ROUNDS._NO_COMPILE
