"""The tiny Hy4 of test_hy4_hf_pack written the way an EXL3 converter writes it: the Engram projections and norms already fused, and the n-gram tables as
`exl3_ngram_trellis` rows in `ngram_embedding.safetensors`. Against the same model with the split names and the decoded rows as a plain table, every way of
reading it gives the same numbers. The reference decoder below is written from the format alone, bit by bit."""
import json
import os
import struct

import numpy as np
import pytest

from kyojin_core.weights import open_weights, residency
from kyojin_core.weights.formats import NGRAM_FMT
from tests.weights import foreign_synth as SY

torch = pytest.importorskip("torch")

from tests.weights import test_hy4_hf_pack as HF  # noqa: E402

DIM = 96                                            # the row of the released tables: 8 heads x 96 per n-gram order
ENGRAM_LAYERS = tuple(i - 1 for i in sorted(HF.ENGRAM))
EMB = "model.layers.{}.engram_layer.multi_head_embedding.embedding."
TABLE = "engram.table.weight"


def mul1_values() -> np.ndarray:
    """all 65536 states of the mul1 codebook: byte sum of state * 0x83DCD12D, as fp16(0x6400 + sum) * fp16(0x1eee) + fp16(0xc931), rounded once to fp16"""
    x = (np.arange(65536, dtype=np.uint64) * 0x83DCD12D) & 0xFFFFFFFF
    s = sum((x >> np.uint64(b)) & np.uint64(255) for b in (0, 8, 16, 24))
    k, bias = (float(np.array(v, np.uint16).view(np.float16)) for v in (0x1EEE, 0xC931))
    return ((1024 + s).astype(np.float32) * np.float32(k) + np.float32(bias)).astype(np.float16).astype(np.float32)


def decode_ref(words: np.ndarray, K: int) -> np.ndarray:
    """uint16 rows [N, 1 + DIM * K / 16]: word 0 the fp16 scale, the rest DIM symbols of K bits; state i = symbols i, i - 1, ... (around the ring) from bit 0 up"""
    states = np.empty((len(words), DIM), np.int64)
    for n, row in enumerate(words):
        stream = int.from_bytes(row[1:].astype("<u2").tobytes(), "little")
        sym = [(stream >> (i * K)) & ((1 << K) - 1) for i in range(DIM)]
        for i in range(DIM):
            states[n, i] = sum(sym[(i - j) % DIM] << (j * K) for j in range(-(-16 // K))) & 0xFFFF
    return mul1_values()[states] * words[:, :1].view(np.float16).astype(np.float32)


def f16(a):
    return np.ascontiguousarray(a).astype(np.float16)


def st(tensors):
    tags = {"float32": "F32", "float16": "F16", "int16": "I16", "int32": "I32", "int64": "I64", "int8": "F8_E4M3", "uint8": "U8"}
    return {n: (tags[str(a.dtype)], a.shape, np.ascontiguousarray(a)) for n, a in tensors.items()}


def write_pack(d, model, side, meta=None, config=None):
    """model.safetensors + its index, and `ngram_embedding.safetensors` beside them, which the index of a released pack does not name"""
    d.mkdir()
    SY.write_safetensors(str(d / "model.safetensors"), st(model))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: "model.safetensors" for n in model}}))
    SY.write_safetensors(str(d / "ngram_embedding.safetensors"), st(side), metadata=meta)
    (d / "config.json").write_text(json.dumps(config))
    return str(d)


def build_packs(root, K: int):
    """-> (split-name pack with the decoded F32 table, fused-name pack with the trellis table, the decoded table)"""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HF, "ED", DIM)
        cfg = HF.config()
        _, h = HF.weights()
    rng = np.random.default_rng(K)
    split = {n: (f16(a) if ".engram_layer." in n and a.dtype == np.float32 and "pre_gamma" not in n else a) for n, a in h.items()}     # the released projections are 16-bit: a loader narrows a matrix by its stored type
    fused, side, tables = dict(split), {}, []
    for L in ENGRAM_LAYERS:
        G = f"model.layers.{L}.engram_layer."
        for part in ("weight", "bias"):
            fused[f"{G}key_proj.{part}"] = f16(np.concatenate([fused.pop(f"{G}key_projs.{j}.{part}") for j in range(4)]))
            fused[f"{G}value_proj.{part}"] = f16(fused[f"{G}value_proj.{part}"])
        for q in ("norm_query", "norm_key"):
            fused[f"{G}{q}.weight"] = f16(np.stack([fused.pop(f"{G}{q}.{j}.weight") for j in range(HF.HC4)]))
        fused[f"{G}branch_scales"] = f16(np.stack([fused.pop(f"{G}unified_per_hc_scales.{j}") for j in range(HF.HC4)]))
        fused[f"{G}head_norm.weight"] = f16(np.stack([fused.pop(f"{G}lookup_per_head_norms.{j}.weight") for j in range(2 * HF.HP)]))
        sizes = np.array([p for order in HF.ENGRAM[L + 1] for p in order], np.int64)
        offs = np.cumsum(sizes) - sizes
        words = rng.integers(0, 65536, (int(sizes.sum()), 1 + DIM * K // 16)).astype(np.uint16)
        words[:, 0] = rng.uniform(0.05, 0.4, len(words)).astype(np.float16).view(np.uint16)
        bias = f16(rng.standard_normal((len(sizes), DIM)) * (1 + L))                  # no two heads alike: a row given another head's bias shows
        rows = decode_ref(words, K) + bias.astype(np.float32)[np.repeat(np.arange(len(sizes)), sizes)]
        tables.append(rows)
        del fused[EMB.format(L) + "weight"]
        split[EMB.format(L) + "weight"] = rows
        side.update({EMB.format(L) + "trellis": words.view(np.int16), EMB.format(L) + "head_bias": bias, EMB.format(L) + "head_offsets": offs,
                     EMB.format(L) + "head_vocab_sizes": sizes, EMB.format(L) + "layer_multipliers": np.arange(3, dtype=np.int64)})
    meta = {"format": "exl3_ngram_trellis", "version": "1", "K": str(K), "codebook": "mul1", "row_dim": str(DIM)}
    root.mkdir(exist_ok=True)
    plain = write_pack(root / "split", split, {}, config=cfg)
    os.remove(os.path.join(plain, "ngram_embedding.safetensors"))
    return plain, write_pack(root / "fused", fused, side, meta, cfg), np.concatenate(tables)


@pytest.fixture(scope="module", params=[3, 4], ids=["K3", "K4"])
def packs(request, tmp_path_factory):
    return (*build_packs(tmp_path_factory.mktemp("hy4x") / "p", request.param), request.param)


def probe_ids(n_rows: int) -> np.ndarray:
    """both ends of every head of both layers, and random rows (with repeats)"""
    first, edges = 0, []
    for L in ENGRAM_LAYERS:
        for p in (p for order in HF.ENGRAM[L + 1] for p in order):
            edges += [first, first + p - 1]
            first += p
    assert first == n_rows
    return np.concatenate([edges, np.random.default_rng(1).integers(0, n_rows, 16 * 12 - len(edges) % 16)]).astype(np.int64).reshape(-1, 16)


def test_the_side_file_is_one_disk_table_and_the_fused_names_are_the_split_ones(packs):
    plain, fused, rows, K = packs
    a, b = open_weights(plain, family="hy4"), open_weights(fused, family="hy4")
    t = b.get(TABLE)
    assert t.ssd and t.fmt == NGRAM_FMT and t.shape == rows.shape and t.nbytes == len(rows) * 2 * (1 + 6 * K) and b.kind == "exl3"
    with pytest.raises(ValueError, match="SSD-resident"):
        t.view()
    names = [n for n in a.names() if ".engram." in n]
    assert names and sorted(names) == sorted(n for n in b.names() if ".engram." in n)
    from kyojin_core.weights.derive import _f32
    for n in names:
        assert a.get(n).shape == b.get(n).shape, n
        np.testing.assert_array_equal(_f32(b.get(n)), _f32(a.get(n)), err_msg=n)
    assert not [n for n in b.unmapped() if ".engram_layer." not in n and "kv_b_proj" not in n]


def test_every_stored_byte_of_the_table_stays_on_disk(packs, monkeypatch):
    _, fused, rows, K = packs
    monkeypatch.setattr(residency, "PACK_BYTES", 0)
    monkeypatch.setattr(residency, "PACK_DEVICE_BYTES", 0)
    ws = open_weights(fused, family="hy4")
    files = [os.path.join(fused, f) for f in ("model.safetensors", "ngram_embedding.safetensors")]
    size = residency.set_pack(files, ws)
    assert residency.PACK_DEVICE_BYTES == size - len(rows) * 2 * (1 + 6 * K)
    assert residency.device_bytes(ws, [TABLE] + [n for n in ws.names() if n.endswith(".trellis")], ws.ssd_tables()) == 0


def reader(kind: str, pack: str):
    t = open_weights(pack, family="hy4").get(TABLE)
    if kind == "torch":
        from kyojin_core.backends.torch_weights_backend import KIT
        from kyojin_core.weights.array_bind import RowTable
        return KIT.bound(RowTable)(t)
    pytest.importorskip("mlx.core")
    from kyojin_core.backends.mlx_pack_backend import KIT
    from kyojin_core.weights.pack_bind import NpRowTable
    return KIT.bound(NpRowTable)(t)


@pytest.mark.parametrize("kind", ["torch", "mlx"])
@pytest.mark.parametrize("chunk,step", [(1 << 13, 256), (1 << 13, 0), (40, 0)], ids=["step", "one-decode", "chunked"])
def test_rows_are_the_reference_decode(packs, kind, chunk, step, monkeypatch):
    from kyojin_core.weights import gguf_common
    monkeypatch.setattr(gguf_common, "NGRAM_DECODE_ROWS", chunk)
    monkeypatch.setattr(gguf_common, "NGRAM_STEP_IDS", step)
    _, fused, rows, _ = packs
    tb = reader(kind, fused)
    ids = probe_ids(len(rows))
    reads = [lambda: tb.rows(ids), lambda: tb.rows(ids[:1])] + ([lambda: tb.rows_dev(ids, "cpu")] if kind == "torch" else [lambda: tb.rows_np(ids)])
    for read, want in zip(reads, (rows[ids], rows[ids[:1]], rows[ids])):
        got = np.asarray(read())
        assert got.dtype == np.float32 and got.shape == want.shape
        assert np.abs(got - want).max() <= 1e-5
    assert tb.prefetch(ids) is not None and np.abs(np.asarray(tb.rows(ids)) - rows[ids]).max() <= 1e-5
    assert tuple(tb.rows(ids[:0]).shape) == (0, 16, DIM)
    with pytest.raises(IndexError):
        tb.rows(np.array([len(rows)]))
    tb.close()


@pytest.mark.parametrize("device_loader", [False, True])
@pytest.mark.parametrize("split", [None, 13])
def test_the_torch_reference_computes_the_same(packs, split, device_loader):
    plain, fused, _, _ = packs
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HF, "ED", DIM)
        a, b = HF.torch_logits(plain, split, device_loader), HF.torch_logits(fused, split, device_loader)
    assert np.isfinite(a).all() and a.std() > 1e-3
    np.testing.assert_allclose(b, a, rtol=0, atol=1e-5)


def test_mlx_computes_the_same(packs):
    pytest.importorskip("mlx.core")
    plain, fused, _, _ = packs
    a, b = HF.mlx_logits(plain), HF.mlx_logits(fused)
    assert np.isfinite(a).all()
    assert np.abs(b - a).max() <= 1e-5


# ---- a step's rows are decoded on the host, a prompt's on the device ---------------------------------------------------------------------------------
@pytest.mark.parametrize("K", range(1, 9))
def test_the_host_decode_of_a_ring_is_the_device_one(K):
    torch = pytest.importorskip("torch")
    from kyojin_core.graph.block_math import NP_OPS
    from kyojin_core.graph.ops import get_ops
    from kyojin_core.ref.exl3 import codebook
    from kyojin_core.weights.pack_ops import ring_values
    rng = np.random.default_rng(K)
    words = rng.integers(0, 65536, (67, 1 + DIM * K // 16)).astype(np.uint16)
    words[:, 0] = rng.uniform(-4, 4, len(words)).astype(np.float16).view(np.uint16)
    words[0, 1:], words[1, 1:] = 0, 0xFFFF
    rings = words.view(np.int16)
    for part in (rings, rings[:1], rings[:0]):
        host = ring_values(NP_OPS, part, codebook(), DIM)
        dev = ring_values(get_ops("torch"), torch.from_numpy(part.copy()), torch.from_numpy(codebook().copy()), DIM).numpy()
        assert host.dtype == dev.dtype == np.float32 and host.shape == (len(part), DIM)
        np.testing.assert_array_equal(host, dev)


@pytest.mark.parametrize("n", [1, 16, 128, 256, 257, 512])
def test_a_step_and_a_prompt_read_the_same_bits(packs, n, monkeypatch):
    """the host decode up to NGRAM_STEP_IDS ids, the array ops past it: same bits, repeated rows and head edges included; every copy to a device is
    asked for non_blocking, and a later read leaves the rows of an earlier one as they were"""
    pytest.importorskip("torch")
    from kyojin_core.weights import gguf_common
    _, fused, rows, _ = packs
    tb = reader("torch", fused)
    o, copies = tb.kit.o, []
    put = o.put
    monkeypatch.setattr(o, "put", lambda a, device=None, non_blocking=False: copies.append((device, non_blocking)) or put(a, device, non_blocking))
    tb.rows_dev(np.zeros(257, np.int64), "cpu")                  # the codebook and the head biases go up once
    pool = probe_ids(len(rows)).reshape(-1)
    pool[1::7] = pool[0]
    first = np.resize(pool, n)
    held = []
    for ids in (first, first[::-1].copy(), np.roll(first, 1)):
        del copies[:]
        got = tb.rows_dev(ids, "cpu")
        assert [nb for dev, nb in copies if dev is not None] == [True] * (1 if n <= gguf_common.NGRAM_STEP_IDS else 3)
        with monkeypatch.context() as mp:
            mp.setattr(gguf_common, "NGRAM_STEP_IDS", 0 if n <= gguf_common.NGRAM_STEP_IDS else 1 << 20)
            np.testing.assert_array_equal(got.numpy(), tb.rows_dev(ids, "cpu").numpy())
        assert np.abs(got.numpy() - rows[ids]).max() <= 1e-5
        held.append((got, got.numpy().copy()))
    for got, was in held:
        np.testing.assert_array_equal(got.numpy(), was)
    tb.close()


def test_the_static_buffers_of_a_step_follow_it(packs, monkeypatch):
    """engram_block.prepare_rows over successive steps: the same buffers, the rows and validity of the step, each copy offered to host_copy.pinned"""
    pytest.importorskip("torch")
    from kyojin_core.backends import host_copy
    from kyojin_core.graph import engram_block as EB
    from kyojin_core.graph.ops import get_ops
    _, fused, rows, _ = packs
    tb, o, state, seen, at = reader("torch", fused), get_ops("torch"), {}, [], None
    pinned = host_copy.pinned
    monkeypatch.setattr(host_copy, "pinned", lambda x, dev: seen.append(tuple(x.shape)) or pinned(x, dev))
    for step in range(5):
        ids = probe_ids(len(rows))[step:step + 2]
        valid = np.array([step % 2 == 0, True])
        del seen[:]
        EB.prepare_rows(o, ids, valid, state, table=tb, head_dim=DIM, dev="cpu")
        got, ok = state["_rows_T"][2]
        assert (2, 1) in seen and state["_rows"] is got and state["_rows_ready"]
        assert at in (None, (got.data_ptr(), ok.data_ptr()))
        at = (got.data_ptr(), ok.data_ptr())
        assert np.abs(got.numpy() - rows[ids]).max() <= 1e-5
        np.testing.assert_array_equal(ok.numpy()[:, 0], valid.astype(np.float32))
    tb.close()


# ---- the engram block itself, every way the engines call it ---------------------------------------------------------------------------------------

def engram_side(kind: str, pack: str):
    """(backend, ops, an engram node's arguments with its weights and table bound)"""
    from kyojin_core.graph.builders import build
    from kyojin_core.weights.pack_descriptor import PackDescriptor
    cfg = PackDescriptor.from_path(pack, config_json_first=True).graph_cfg()
    if kind == "torch":
        from kyojin_core.add import wire
        from kyojin_core.backends.torch_ref import TorchRef
        desc = PackDescriptor.from_path(pack)
        ws = wire.open_ws(pack, desc.config)
        g, W, be = build(desc.graph_cfg(), wire.graph_names(ws, desc.config)), wire.torch_weights(ws, "cpu"), TorchRef()
    else:
        pytest.importorskip("mlx.core")
        from kyojin_core.backends.mlx import MLXBackend
        from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
        W = MlxPackWeights(pack, family="hy4")
        g, be = build(cfg, set(W.names())), MLXBackend()
    node = next(n for n in g.nodes if n.block == "engram")
    return be, be.engram_ops, dict(node.params, **{role: W(name) for role, name in node.weights.items()})


def block_runs(kind: str, pack: str) -> dict:
    """the block's outputs: one pass, a token at a time, a prompt with staged rows, the static rows of a captured graph, two lanes batched, after a rewind"""
    from kyojin_core.graph import engram_block as EB
    from kyojin_core.engine.ngram_hash import ENGRAM_HP, engram_compute_ids
    from kyojin_core.spec.state_iface import rewind_states, snapshot_states
    be, o, args = engram_side(kind, pack)
    toks = np.asarray((HF.IDS * 2)[:40], np.int64)
    x = o.asarray(np.random.default_rng(2).standard_normal((len(toks), HF.HC4, HF.H)).astype(np.float32))
    hp = {k: args[k] for k in ENGRAM_HP}
    new = lambda: {"toks": np.empty(0, np.int64), "_tm_np": None}
    dev = o.device_of(x)
    host = lambda y: np.asarray(y, np.float32).copy()

    def run(a, b, state):
        be._host_tokens = toks[a:b]
        return be.engram(x[a:b], o.asarray(toks[a:b]), state=state, **args)

    out = {"whole": host(run(0, 40, new()))}
    s = new()
    out["steps"] = np.concatenate([host(run(i, i + 1, s)) for i in range(40)])
    s = new()                                                      # engram_block.stage: ids hashed ahead, the rows read at the layer's turn
    ids, valid = engram_compute_ids(toks, s, **hp)
    args["table"].prefetch(ids)
    s.update(_rows_T={40: EB.StagedRows(args["table"], ids, valid, dev)}, _rows_ready=True)
    out["staged"] = host(run(0, 40, s))
    if kind == "torch":                                            # engram_block.prepare_rows: the static buffers a captured step reads (torch only)
        s, parts = new(), []
        for a in range(0, 40, 4):
            ids, valid = engram_compute_ids(toks[a:a + 4], s, **hp)
            EB.prepare_rows(o, ids, valid, s, table=args["table"], head_dim=args["head_dim"], dev=dev)
            parts.append(host(run(a, a + 4, s)))
        out["prepared"] = np.concatenate(parts)
    lanes = [new(), new()]
    be._host_tokens = toks[:8]
    y = be.engram_batch(x[:8], o.asarray(toks[:8]), states=lanes, rows=4, **args)
    if kind == "mlx":
        out["batched"] = host(y)
        each = [new(), new()]
        out["lanes"] = np.concatenate([host(run(4 * r, 4 * r + 4, each[r])) for r in range(2)])
    else:
        assert y is None                                           # a torch table has no host read: the executor runs a lane at a time
    s = new()
    run(0, 20, s)
    snap = snapshot_states({"e": s})
    run(20, 30, s)
    assert rewind_states({"e": s}, snap, 0)
    out["resumed"] = host(run(20, 40, s))
    return out


@pytest.mark.parametrize("kind", ["torch", "mlx"])
def test_every_engram_path_reads_the_same_rows(packs, kind):
    plain, fused, _, _ = packs
    a, b = block_runs(kind, plain), block_runs(kind, fused)
    assert a.keys() == b.keys()
    for k in a:
        assert np.abs(a[k] - b[k]).max() <= 1e-5, k
    same = 1e-5 * np.abs(b["whole"]).max()                          # between paths: a GEMM of 1 row and one of 40 add in another order
    for k in {"steps", "staged", "prepared"} & b.keys():
        assert np.abs(b[k] - b["whole"]).max() <= same, k
    assert np.abs(b["resumed"] - b["whole"][20:]).max() <= same
    if kind == "mlx":
        assert np.abs(b["batched"] - b["lanes"]).max() <= same


# ---- other ways a pack keeps its table, and the ones that must not load ----------------------------------------------------------------------------

def test_fused_names_beside_an_unquantised_table_kept_in_linked_shards(tmp_path):
    """an EXL3 converter may copy the table as stored (`.weight` rows), and a user may link the shards in"""
    plain, fused, rows = build_packs(tmp_path / "p", 3)
    os.remove(os.path.join(fused, "ngram_embedding.safetensors"))
    store = tmp_path / "store"
    store.mkdir()
    first = 0
    for L in ENGRAM_LAYERS:
        n = sum(p for order in HF.ENGRAM[L + 1] for p in order)
        SY.write_safetensors(str(store / f"e{L}.safetensors"), st({EMB.format(L) + "weight": rows[first:first + n]}))
        os.symlink(store / f"e{L}.safetensors", os.path.join(fused, f"engram-{L}.safetensors"))
        first += n
    ws = open_weights(fused, family="hy4")
    assert ws.get(TABLE).fmt == "f32" and ws.get(TABLE).shape == rows.shape
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(HF, "ED", DIM)
        np.testing.assert_allclose(HF.torch_logits(fused, 13), HF.torch_logits(plain, 13), rtol=0, atol=1e-5)


def _edit_header(path, edit):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr, data = json.loads(f.read(n)), f.read()
    edit(hdr)
    h = json.dumps(hdr).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + data)


@pytest.mark.parametrize("edit, message", [
    (lambda h: h["__metadata__"].update(format="something_else"), "not an exl3_ngram_trellis"),
    (lambda h: h["__metadata__"].update(codebook="3inst"), "not an exl3_ngram_trellis"),
    (lambda h: h["__metadata__"].update(K="4"), "do not fit K=4"),
    (lambda h: h.pop(EMB.format(1) + "head_offsets"), "lacks"),
])
def test_a_table_that_does_not_describe_its_rows_is_refused(tmp_path, edit, message):
    _, fused, _ = build_packs(tmp_path / "p", 3)
    _edit_header(os.path.join(fused, "ngram_embedding.safetensors"), edit)
    with pytest.raises(ValueError, match=message):
        open_weights(fused, family="hy4")


# ---- the pack's vision tower: EXL3 attention / MLP beside dense convolutions, under the released names ---------------------------------------------

VH, VI, VO = 128, 256, 64                          # EXL3 sides are multiples of 128


def exl3_group(r, kin: int, nout: int) -> dict:
    """the stored parts of one random 6-bit mul1 matrix [nout, kin]"""
    return {"trellis": r.integers(-2 ** 15, 2 ** 15, (kin // 16, nout // 16, 96)).astype(np.int16), "suh": f16(r.uniform(0.05, 0.15, kin)),
            "svh": f16(r.uniform(0.05, 0.15, nout)), "mul1": np.array(0, np.int32)}


def exl3_dense(parts: dict) -> np.ndarray:
    from kyojin_core.ref.exl3 import CB_MUL1, dequant
    return f16(np.asarray(dequant(*(torch.from_numpy(parts[k]) for k in ("trellis", "suh", "svh")), CB_MUL1)).T)


def write_tower(d, quantised: bool):
    """a one-layer `nope_conv_newline` tower: its projections as EXL3 groups, or as the dense matrices they decode to"""
    r = np.random.default_rng(7)
    w = lambda *s, k=0.05: f16(r.standard_normal(s) * k)
    t = {"vit.embeddings.patch_embedding.weight": w(VH, 3, 16, 16), "vit.embeddings.patch_embedding.bias": w(VH),
         "vit.embeddings.position_embedding.weight": w(17, VH, k=0.5), "vit.perceive.norm.weight": f16(np.ones(VH)),
         "vit.perceive.proj.0.weight": w(VI, VH, 2, 2), "vit.perceive.proj.0.bias": w(VI), "vit.perceive.proj.2.weight": w(VO, VI, 1, 1),
         "vit.perceive.proj.2.bias": w(VO), "vit.perceive.image_newline": w(VO, k=0.5)}
    B = "vit.layers.0."
    for n in ("input_layernorm", "post_attention_layernorm"):
        t[B + n + ".weight"], t[B + n + ".bias"] = f16(np.ones(VH)), w(VH)
    lins = [(f"self_attn.{n}_proj", VH, VH) for n in "qkvo"] + [("mlp.dense_h_to_4h", VH, VI), ("mlp.dense_4h_to_h", VI, VH)]
    for name, kin, nout in lins:
        parts = exl3_group(r, kin, nout)
        t[B + name + ".bias"] = w(nout)
        t.update({f"{B}{name}.{k}": v for k, v in parts.items()} if quantised else {B + name + ".weight": exl3_dense(parts)})
    vc = {"model_type": "hy_v4_flash", "hidden_size": VH, "num_attention_heads": 2, "num_hidden_layers": 1, "intermediate_size": VI, "out_hidden_size": VO,
          "patch_size": 16, "temporal_patch_size": 1, "spatial_merge_size": 2, "rms_norm_eps": 1e-5, "hidden_act": "gelu"}
    d.mkdir()
    SY.write_safetensors(str(d / "model-00001-of-00001.safetensors"), st(t))
    (d / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash", "image_token_id": 5, "vision_config": vc}))
    return str(d)


@pytest.mark.parametrize("device", ["cpu", "mlx"])
def test_the_vision_tower_reads_its_exl3_projections(tmp_path, device):
    if device == "mlx":
        mx = pytest.importorskip("mlx.core")
        if not mx.metal.is_available():
            pytest.skip("Metal")
    from kyojin_core.vision import base
    px = np.random.default_rng(3).standard_normal((12, 768)).astype(np.float32) * 0.2
    out = []
    for quantised in (False, True):
        lines = []
        v = base.load(write_tower(tmp_path / str(quantised), quantised), device, log=lines.append)
        assert v is not None, lines
        x = torch.from_numpy(px) if device == "cpu" else mx.array(px)
        rows = v.tower._load().encode(x, (1, 2, 6))[0]                       # the tower itself, under the served wrapper
        out.append(rows.float().numpy() if device == "cpu" else np.array(rows.astype(mx.float32)))
    assert out[0].shape == out[1].shape == (4, VO) and np.isfinite(out[1]).all()                       # 1 row of 3 merged patches + its newline
    assert np.abs(out[1] - out[0]).max() <= 2e-2 * np.abs(out[0]).max()                                 # fp16 products, rounded in another order


# ---- the pack's block drafter: `mtp.safetensors`, EXL3 matrices under the released `model.dfly_layers.*` names --------------------------------------

DCFG = {"draft.kv_layers": [1, 3], "draft.slots": 7, "draft.mask_token_id": 5, "draft.eps": 1e-5, "attention.kv_lora_rank": 96,
        "rope.freq_base": 1e4, "attention.head_count": [2] * 4, "rope.dimension_count": 32}
DD, DV = 128, 128                                  # hidden and vocabulary


def drafter_shapes() -> dict:
    """canonical name -> (shape, stored as EXL3)"""
    s = {"embed.weight": ((DV, DD), False), "head.weight": ((DV, DD), True), "dfly.fusion.proj.weight": ((DD, 2 * DD), True)}
    s.update({f"dfly.fusion.{n}": ((DD,), False) for n in ("enorm.weight", "hnorm.weight", "gate", "gate1", "gate2")})
    s.update({f"dfly.{n}": (shape, False) for n, shape in (
        ("final_norm.weight", (DD,)), ("lc.hidden_norm.weight", (DD,)), ("lc.embed_norm.weight", (DD,)), ("lc.gate.weight", (16, 2 * DD)),
        ("lc.up.weight", (16, 2 * DD)), ("lc.down.weight", (8, 16)), ("lc.out.weight", (DV, 8)), ("lc.slot_scale", (7,)),
        ("conf.weight", (1, DD + 8)), ("conf.bias", (1,)))})
    for i in range(2):
        for n, shape, q in (("input_norm", (DD,), False), ("attn.q_a", (128, DD), True), ("attn.q_a_norm", (128,), False), ("attn.q_b", (128, 128), True),
                            ("attn.kv_a", (128, DD), True), ("attn.kv_a_norm", (96,), False), ("attn.kv_b", (192, 96), False),
                            ("attn.gate", (128, DD), True), ("attn.o", (DD, 128), True), ("attn.post_norm", (DD,), False), ("ffn_norm", (DD,), False),
                            ("mlp.gate", (128, DD), True), ("mlp.up", (128, DD), True), ("mlp.down", (DD, 128), True)):
            s[f"dfly.{i}.{n}.weight"] = (shape, q)
        s[f"dfly.{i}.attn.sinks"] = ((2,), False)
    return s


def released_name(canon: str) -> str:
    if canon in ("embed.weight", "head.weight"):
        return {"embed.weight": "model.embed_tokens.weight", "head.weight": "lm_head.weight"}[canon]
    import re
    from kyojin_core import weights
    table = json.load(open(os.path.join(os.path.dirname(weights.__file__), "tables", "hy4.json")))
    native = {c: n for n, c, *_ in table["hf"] if n.startswith("model.dfly_layers.")}
    layer = re.match(r"dfly\.(\d+)\.", canon)
    return native[canon.replace(f".{layer[1]}.", ".{L}.", 1)].format(L=layer[1]) if layer else native[canon]


def write_drafter(d, quantised: bool):
    r = np.random.default_rng(11)
    trunk, mtp = {}, {}
    for canon, (shape, q) in drafter_shapes().items():
        out, name = (mtp if canon.startswith("dfly.") else trunk), released_name(canon)
        if q:
            parts = exl3_group(r, shape[1], shape[0])
            stem = name.removesuffix(".weight")
            out.update({f"{stem}.{k}": v for k, v in parts.items()} if quantised else {name: exl3_dense(parts)})
        else:
            a = np.ones(shape) if "norm" in canon or canon.endswith("slot_scale") else r.standard_normal(shape) * 0.3
            out[name] = f16(a)
    d.mkdir()
    for f, t in (("model.safetensors", trunk), ("mtp.safetensors", mtp)):
        SY.write_safetensors(str(d / f), st(t))
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {n: f for f, t in (("model.safetensors", trunk), ("mtp.safetensors", mtp)) for n in t}}))
    return str(d)


def test_the_block_drafter_binds_and_drafts_from_its_exl3_file(tmp_path):
    """the GPU loaders hand the drafter its EXL3 matrices as stored; here the backend decodes one at each product (their kernels need a GPU)"""
    from kyojin_core.add import wire
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.spec.heads.shared_kv import SharedKvDrafter, SharedKvHead

    class Decoding(TorchRef):
        used = set()

        def linear(self, x, *, weight, bias=None):
            if getattr(weight, "fmt", "") == "exl3":
                self.used.add(weight.name)
                kin, nout = weight.shape[1], weight.shape[0]
                parts = {"trellis": weight.parts["trellis"].view().view("<i2").reshape(kin // 16, nout // 16, -1),
                         **{k: weight.parts[k].view().view("<f2").reshape(-1) for k in ("suh", "svh")}}
                weight = torch.from_numpy(exl3_dense({k: np.array(v) for k, v in parts.items()})).float()
            return super().linear(x, weight=weight, bias=bias)

        def lm_head(self, x, *, vocab, softcap, weight, mult=1.0):              # a head kept as stored: the backend's own linear, as on a GPU
            return self.linear(x, weight=weight).float()[..., :vocab]

    g = torch.Generator().manual_seed(1)
    trunk = type("Ex", (), {})()
    trunk.state = {f"kv{i}": {"k": torch.randn(20, 128, generator=g)} for i in DCFG["draft.kv_layers"]}
    rows = torch.randn(11, DD, generator=g)
    drafts = []
    quant = [n for n, (_, q) in drafter_shapes().items() if q]
    for quantised in (False, True):
        ws = open_weights(write_drafter(tmp_path / str(quantised), quantised), family="hy4")
        assert not [n for n, (shape, _) in drafter_shapes().items() if n not in ws or tuple(ws.get(n).shape) != shape]
        assert {ws.get(n).fmt for n in quant} == {"exl3" if quantised else "f16"}
        dense = wire.torch_weights(ws, "cpu")
        head = SharedKvHead(DCFG, lambda n: ws.get(n) if ws.get(n).fmt == "exl3" else dense(n), be=Decoding("cpu"))
        d = SharedKvDrafter(head, depth=4)
        d.attach_trunk(trunk)
        d.reset(list(range(1, 13)))
        d.prefill_chunk(rows, 0)
        drafts.append(d.propose_conf(4))
    assert Decoding.used == set(quant)                                                          # every EXL3 matrix took part in the draft
    assert len(drafts[0][0]) == 4 and drafts[1][0] == drafts[0][0]
    np.testing.assert_allclose(drafts[1][1], drafts[0][1], rtol=0, atol=1e-5)


def test_the_block_drafter_slices_padded_kv_a(tmp_path):
    """Padded DFly attn.kv_a (> kv_lora + rope_dim, as in EXL3 packs) drafts identically to the exact width."""
    from kyojin_core.add import wire
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.spec.heads.shared_kv import SharedKvDrafter, SharedKvHead

    ws = open_weights(write_drafter(tmp_path / "dense", False), family="hy4")
    dense = wire.torch_weights(ws, "cpu")
    g = torch.Generator().manual_seed(9)
    trunk = type("Ex", (), {})()
    trunk.state = {f"kv{i}": {"k": torch.randn(20, 128, generator=g)} for i in DCFG["draft.kv_layers"]}
    rows = torch.randn(11, DD, generator=g)

    def run_with(loader):
        d = SharedKvDrafter(SharedKvHead(DCFG, loader, be=TorchRef("cpu")), depth=4)
        d.attach_trunk(trunk)
        d.reset(list(range(1, 13)))
        d.prefill_chunk(rows, 0)
        return d.propose_conf(4)

    def padded_loader(name):
        w = dense(name)
        if name.endswith(".attn.kv_a.weight"):
            return torch.cat([w, torch.full((64, w.shape[1]), 5.0, dtype=w.dtype)], dim=0)
        return w

    ref = run_with(dense)
    got = run_with(padded_loader)
    assert got[0] == ref[0]
    np.testing.assert_allclose(got[1], ref[1], rtol=0, atol=1e-5)


def mlx_trunk(keys: dict, upto: int, cls):
    """an executor whose key stores hold the first `upto` rows of keys[layer], behind a buffer longer than they are"""
    import mlx.core as mx
    R, ex = DCFG["attention.kv_lora_rank"], type("Ex", (), {})()
    ex.state = {}
    for i, k in keys.items():
        kv = ex.state[f"kv{i}"] = cls({})
        k = mx.array(k[:upto]).astype(mx.float16)
        kv.append(k[:, :R], k[:, R:])
    return ex


def test_the_block_drafter_runs_on_mlx_as_on_torch(tmp_path):
    """one head, two tables: the same tokens and confidences as the torch reference, from dense and from EXL3 matrices, compiled and eager; then what the
    engine does to a drafter between rounds"""
    pytest.importorskip("mlx.core")
    import mlx.core as mx
    from kyojin_core.add import wire
    from kyojin_core.backends.mlx import MLXBackend
    from kyojin_core.backends.mlx_mla import MlaKV
    from kyojin_core.backends.mlx_pack_backend import MlxPackWeights
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.spec.heads.shared_kv import SharedKvDrafter, SharedKvHead

    r = np.random.default_rng(3)
    keys = {i: r.standard_normal((40, 128)).astype(np.float16) for i in DCFG["draft.kv_layers"]}
    rows, ids = r.standard_normal((30, DD)).astype(np.float16), list(range(1, 32))
    dirs = {q: write_drafter(tmp_path / str(q), q) for q in (False, True)}

    def fed(head, trunk, n=12):
        d = SharedKvDrafter(head, depth=4)
        d.attach_trunk(trunk)
        d.reset(ids[:n])
        d.prefill_chunk((torch.from_numpy(rows[:n - 1]).float() if head.OPS == "torch" else mx.array(rows[:n - 1])), 0)
        return d

    def close(a, b, atol):
        assert a[0] == b[0] and len(a[0]) == 4
        np.testing.assert_allclose(a[1], b[1], rtol=0, atol=atol)

    ref_trunk = type("Ex", (), {})()
    ref_trunk.state = {f"kv{i}": {"k": torch.from_numpy(k).float()} for i, k in keys.items()}
    ref = fed(SharedKvHead(DCFG, wire.torch_weights(open_weights(dirs[False], family="hy4"), "cpu"), be=TorchRef("cpu")), ref_trunk).propose_conf(4)
    for q in (False, True):
        head = SharedKvHead(DCFG, MlxPackWeights(dirs[q], family="hy4"), kind="mlx", be=MLXBackend())
        assert head.vocab == DV
        d = fed(head, mlx_trunk(keys, 20, MlaKV))
        got = d.propose_conf(4)
        close(got, ref, 0.02)
        assert head.compile_on and len(head._traced) == 1                  # the compiled pass drafted, no silent fall back
        head.compile_on = False
        close(d.propose_conf(4), got, 5e-3)
        head.compile_on = True

        plain = {n: fed(head, mlx_trunk(keys, 40, MlaKV), n).propose_conf(4) for n in (12, 17)}
        close(plain[12], got, 1e-6)                                        # rows of the store past the committed ones are never read
        lanes = [fed(head, mlx_trunk(keys, 40, MlaKV), n) for n in (12, 17)]
        for toks, conf, n in zip(*SharedKvDrafter.batch_propose(lanes, 4), (12, 17)):
            close((toks, conf), plain[n], 5e-3)

        twin = SharedKvDrafter(head, depth=4)                              # another session takes the prefix over, on its own keys
        twin.attach_trunk(mlx_trunk(keys, 40, MlaKV))
        assert twin.clone_from(lanes[1], ids[:17], 16)
        close(twin.propose_conf(4), plain[17], 1e-6)
        assert twin.can_reuse_prefix(ids[:12], 9) and twin.reuse_prefix(ids[:12], 9)
        twin.prefill_chunk(mx.array(rows[9:11]), 9)                        # the rows after the reused prefix
        close(twin.propose_conf(4), plain[12], 1e-6)
