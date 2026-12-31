"""DFlash2 CPU reference: generic DF2P pack reader, Q4_0 dequant, block forward, greedy parity."""
import os

import numpy as np
import pytest

from kyojin_core.spec.dflash2_pack import (
    DFlash2Pack,
    DFlash2PackError,
    BlockLayout,
    dequant_block,
)
from kyojin_core.spec.heads.context_drafter import ContextDrafter
from kyojin_core.spec.heads.dflash2 import DFlash2Config
from tests.spec.dflash2_ref import DFlash2DraftHead, NamedPack, pack_bytes, pack_tensor_name


def _real_pack_path() -> str:
    cands = []
    if os.environ.get("KYOJIN_DFLASH2_PACK"):
        cands.append(os.environ["KYOJIN_DFLASH2_PACK"])
    cands += [
        "/srv/models/chameleon/dflash2/dflash2-q4_0-sel4.pack",
        os.path.expanduser("~/models/chameleon/dflash2/dflash2-q4_0-sel4.pack"),
        os.path.expanduser("~/work/scratch_dflash2/dflash2-q4_0-sel4.pack"),
    ]
    for path in cands:
        if os.path.isfile(path):
            return path
    pytest.skip("real dflash2-q4_0-sel4.pack absent (set KYOJIN_DFLASH2_PACK or fetch from rocm-apu)")
    raise AssertionError("unreachable")


CFG = {
    "hidden": "64", "heads": "2", "kv_heads": "1", "inter": "64", "layers": "2", "block": "4",
    "conv_kernel": "2", "conv_group": "8", "rank": "32", "top_k": "4", "window": "16",
    "mask_token": "31", "rope_theta": "10000", "eps": "1e-6", "head_dim": "32", "vocab": "32",
    "taps": "0,1,2,3,4",
}


def _q4_bytes(shape, seed, zero=False):
    n = int(shape[0]) * int(shape[1])
    assert n % 32 == 0
    nb = n // 32
    if zero:
        scales = np.zeros(nb, dtype=np.float16)
        nib = np.zeros((nb, 16), dtype=np.uint8)
    else:
        rng = np.random.default_rng(seed)
        scales = (rng.integers(1, 8, size=nb).astype(np.float16) * np.float16(0.005)).astype("<f2")
        nib = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
    blocks = np.empty((nb, 18), dtype=np.uint8)
    blocks[:, :2] = scales.view(np.uint8).reshape(nb, 2)
    blocks[:, 2:] = nib
    return blocks.tobytes()


def _q8_bytes(shape, seed, zero=False):
    n = int(shape[0]) * int(shape[1])
    assert n % 32 == 0
    nb = n // 32
    if zero:
        scales = np.zeros(nb, dtype=np.float16)
        q = np.zeros((nb, 32), dtype=np.int8)
    else:
        rng = np.random.default_rng(seed)
        scales = (rng.integers(1, 8, size=nb).astype(np.float16) * np.float16(0.0005)).astype("<f2")
        q = rng.integers(-128, 128, size=(nb, 32), dtype=np.int16).astype(np.int8)
    blocks = np.empty((nb, BlockLayout["q8_0"][1]), dtype=np.uint8)
    blocks[:, :2] = scales.view(np.uint8).reshape(nb, 2)
    blocks[:, 2:] = q.view(np.uint8)
    return blocks.tobytes()


def _f32_bytes(values):
    return np.asarray(values, dtype="<f4").tobytes()


def _build_pack(path, *, zero_codebooks=True, seed=11, quant="q4_0"):
    assert quant in ("q4_0", "q8_0")
    E, FEAT, V, RANK, HD, KV, FF, NH, G, K = 64, 320, 32, 32, 32, 32, 64, 2, 8, 2
    tensors = []
    enc = _q4_bytes if quant == "q4_0" else _q8_bytes

    def q(name, rows, cols, s=None, zero=False):
        tensors.append((name, quant, (rows, cols), enc((rows, cols), seed + (s or len(tensors)), zero=zero)))

    def v(name, values):
        values = np.asarray(values, dtype=np.float32)
        tensors.append((name, "f32", (1, values.size), _f32_bytes(values)))

    rng = np.random.default_rng(seed)
    q("fc.weight", E, FEAT)
    v("hidden_norm.weight", np.ones(E, dtype=np.float32))
    v("norm.weight", np.ones(E, dtype=np.float32))
    q("candidate_selector.hidden_projection.weight", RANK, E)
    q("candidate_selector.predecessor_codebook", V, RANK, zero=zero_codebooks)
    q("candidate_selector.successor_codebook", V, RANK, zero=zero_codebooks)
    for l in range(2):
        b = f"layers.{l}."
        v(b + "input_layernorm.weight", np.ones(E, dtype=np.float32))
        v(b + "post_attention_layernorm.weight", np.ones(E, dtype=np.float32))
        v(b + "self_attn.q_norm.weight", np.ones(HD, dtype=np.float32))
        v(b + "self_attn.k_norm.weight", np.ones(HD, dtype=np.float32))
        q(b + "self_attn.q_proj.weight", NH * HD, E)
        q(b + "self_attn.k_proj.weight", KV, E)
        q(b + "self_attn.v_proj.weight", KV, E)
        q(b + "self_attn.o_proj.weight", E, NH * HD)
        q(b + "mlp.gate_proj.weight", FF, E)
        q(b + "mlp.up_proj.weight", FF, E)
        q(b + "mlp.down_proj.weight", E, FF)
        v(b + "attention_conv.base_kernel", rng.normal(0, 0.05, size=2 * K * E))
        v(b + "mlp_conv.base_kernel", rng.normal(0, 0.05, size=2 * K * E))
        q(b + "attention_conv.kernel_projection.weight", 2 * K * G, E)
        q(b + "mlp_conv.kernel_projection.weight", 2 * K * G, E)
    path.write_bytes(pack_bytes(CFG, tensors))
    embed = rng.normal(0, 0.1, size=(V, E)).astype(np.float32)
    head = np.zeros((V, E), dtype=np.float32)
    return DFlash2Pack(str(path)), embed, head


def test_q8_0_dequant_reference():
    scale = np.float16(0.5)
    qs = np.arange(-16, 16, dtype=np.int8)
    block = scale.tobytes() + qs.tobytes()
    out = dequant_block("q8_0", block, (32,))
    np.testing.assert_allclose(out, qs.astype(np.float32) * 0.5)
    # all 0xff int8 = -1, times scale
    out2 = dequant_block("q8_0", np.float16(2.0).tobytes() + b"\xff" * 32, (32,))
    np.testing.assert_allclose(out2, np.full(32, -2.0, dtype=np.float32))
    with pytest.raises(DFlash2PackError, match="q8_0 data size"):
        dequant_block("q8_0", b"\0" * 33, (32,))
    with pytest.raises(DFlash2PackError, match="q8_0 shape"):
        dequant_block("q8_0", block, (64,))
    # blocks are row-major 32-value groups; two scales stay independent
    raw = scale.tobytes() + qs.tobytes() + np.float16(0.25).tobytes() + qs.tobytes()
    got = dequant_block("q8_0", raw, (2, 32))
    np.testing.assert_allclose(got[0], qs.astype(np.float32) * 0.5)
    np.testing.assert_allclose(got[1], qs.astype(np.float32) * 0.25)


def test_q8_0_pack_tensor_and_matrix(tmp_path):
    pack, _, _ = _build_pack(tmp_path / "tiny_q8.pack", quant="q8_0")
    try:
        assert pack.tensors["fc.weight"].quant == "q8_0"
        assert pack.tensors["fc.weight"].nbytes == (64 * 320 // 32) * BlockLayout["q8_0"][1]
        raw = pack.raw("fc.weight")
        np.testing.assert_allclose(NamedPack(pack).matrix("fc.weight", 64, 320), dequant_block("q8_0", raw, (64, 320)))
        np.testing.assert_allclose(pack.tensor("fc.weight"), dequant_block("q8_0", raw, (64, 320)))
        assert pack.tensors["fc.weight"].quant == "q8_0"
    finally:
        pack.close()


def test_pack_reads_q4_0_or_q8_0_blocks(tmp_path):
    p = tmp_path / "q8.pack"
    raw = _q8_bytes((32, 32), 3)
    p.write_bytes(pack_bytes(CFG, [("fc.weight", "q8_0", (32, 32), raw)]))
    pack = DFlash2Pack(str(p))
    try:
        info = pack.tensors["fc.weight"]
        assert info.quant == "q8_0" and info.elements == 1024 and info.nbytes == 32 * BlockLayout["q8_0"][1]
        np.testing.assert_allclose(NamedPack(pack).matrix("fc.weight", 32, 32), dequant_block("q8_0", raw, (32, 32)))
    finally:
        pack.close()


def test_q4_0_dequant_reference():
    scale = np.float16(2.0)
    block = bytearray(scale.tobytes() + bytes(range(16)))
    out = dequant_block("q4_0", bytes(block), (32,))
    low = (np.arange(16, dtype=np.float32) - 8.0) * 2.0
    high = np.full(16, -8.0 * 2.0, dtype=np.float32)
    np.testing.assert_allclose(out, np.concatenate([low, high]))
    # a block of all 0xff: both nibbles are 15 -> +7 * scale
    out2 = dequant_block("q4_0", np.float16(0.5).tobytes() + b"\xff" * 16, (32,))
    np.testing.assert_allclose(out2, np.full(32, 3.5, dtype=np.float32))


def test_pack_reader_config_tensors_aliases_and_errors(tmp_path):
    pack, _, _ = _build_pack(tmp_path / "tiny.pack")
    try:
        assert pack.config["hidden"] == "64"
        assert pack.config["taps"] == "0,1,2,3,4"
        assert "layers.0.self_attn.q_proj.weight" in pack.tensors
        assert pack_tensor_name("blk.0.attn_q.weight") == "layers.0.self_attn.q_proj.weight"
        assert pack_tensor_name("enc.output_norm.weight") == "hidden_norm.weight"
        named = NamedPack(pack)
        assert named.vector("blk.0.attn_norm.weight", 64).shape == (64,)
        m = named.matrix("blk.0.attn_q.weight", 64, 64)
        assert m.shape == (64, 64) and m.dtype == np.float32
        info = pack.tensors["layers.0.self_attn.q_proj.weight"]
        raw = pack.raw("layers.0.self_attn.q_proj.weight")
        np.testing.assert_allclose(m, dequant_block("q4_0", raw).reshape(64, 64))
        assert info.quant == "q4_0" and info.elements == 64 * 64
        cfg = DFlash2Config.from_pack(pack)
        assert cfg.target_layers == (1, 2, 3, 4, 5)
        assert cfg.max_draft == 3
    finally:
        pack.close()

    def bad(data, match):
        p = tmp_path / "bad.pack"
        p.write_bytes(data)
        with pytest.raises(DFlash2PackError, match=match):
            DFlash2Pack(str(p))

    good = (tmp_path / "tiny.pack").read_bytes()
    bad(b"XXXX" + good[4:], "invalid DFlash2 pack header")
    bad(good[:4] + (2).to_bytes(4, "little") + good[8:], "invalid DFlash2 pack header")
    bad(good[:8] + (len(good)).to_bytes(4, "little") + good[12:], "header exceeds file size")

    def one_pack(header, body=b""):
        hb = ("\n".join(header) + "\n").encode()
        return b"DF2P" + (1).to_bytes(4, "little") + len(hb).to_bytes(4, "little") + hb + body

    bad(one_pack(["cfg hidden 64", "junk"]), "unknown DFlash2 pack header record")
    bad(one_pack(["t a q4_0 32 32 0 576", "t a q4_0 32 32 576 576", "end"], b"\0" * 1152),
        "duplicate DFlash2 pack tensor")
    bad(one_pack(["t a q4_0 32 32 0 18", "end"], b"\0" * 18), "tensor size mismatch")
    bad(one_pack(["t a q4_0 32 32 0 576"], b"\0" * 18), "invalid DFlash2 pack tensor record")
    bad(one_pack(["t a q8_0 32 32 0 576"], b"\0" * 576), "tensor size mismatch")
    bad(one_pack(["t a q8_0 33 1 0 34"], b"\0" * 34), "tensor size mismatch")
    bad(one_pack(["t a f16 32 32 0 2048"], b"\0" * 2048), "unsupported DFlash2 pack tensor type")
    bad(one_pack(["t a f32 32 32 0 16"], b"\0" * 16), "tensor size mismatch")


def test_real_dflash2_pack_config_and_every_tensor_shape_dtype():
    """Real dflash2-q4_0-sel4.pack (HF 8-momo-8/chameleon, apache-2.0; sha 5998c272...)."""
    path = _real_pack_path()
    pack = DFlash2Pack(path)
    try:
        assert pack.size == 222655488 and pack.data_offset == 8192
        assert pack.config == {
            "block": "8", "conv_group": "16", "conv_kernel": "2", "eps": "1e-06", "head_dim": "128",
            "heads": "16", "hidden": "2048", "inter": "6144", "kv_heads": "2", "layers": "5",
            "mask_token": "248077", "rank": "256", "rope_theta": "10000000",
            "source": "RadixArk/Qwen4-35B-A3B-Dflash2", "taps": "19,23,27,31,35",
            "top_k": "16", "vocab": "248320", "window": "2048",
        }
        E, H, HD, KV, FF, V, R = 2048, 16, 128, 2 * 128, 6144, 248320, 256
        expected = {
            "fc.weight": ("q4_0", (E, 5 * E)),
            "hidden_norm.weight": ("f32", (E, 1)),
            "norm.weight": ("f32", (E, 1)),
            "candidate_selector.hidden_projection.weight": ("q4_0", (R, E)),
            "candidate_selector.predecessor_codebook": ("q4_0", (V, R)),
            "candidate_selector.successor_codebook": ("q4_0", (V, R)),
        }
        for l in range(5):
            p = f"layers.{l}."
            expected.update({
                p + "input_layernorm.weight": ("f32", (E, 1)),
                p + "post_attention_layernorm.weight": ("f32", (E, 1)),
                p + "self_attn.q_norm.weight": ("f32", (HD, 1)),
                p + "self_attn.k_norm.weight": ("f32", (HD, 1)),
                p + "self_attn.q_proj.weight": ("q4_0", (H * HD, E)),
                p + "self_attn.k_proj.weight": ("q4_0", (KV, E)),
                p + "self_attn.v_proj.weight": ("q4_0", (KV, E)),
                p + "self_attn.o_proj.weight": ("q4_0", (E, H * HD)),
                p + "mlp.gate_proj.weight": ("q4_0", (FF, E)),
                p + "mlp.up_proj.weight": ("q4_0", (FF, E)),
                p + "mlp.down_proj.weight": ("q4_0", (E, FF)),
                p + "attention_conv.base_kernel": ("f32", (4, E)),
                p + "mlp_conv.base_kernel": ("f32", (4, E)),
                p + "attention_conv.kernel_projection.weight": ("q4_0", (512, E)),
                p + "mlp_conv.kernel_projection.weight": ("q4_0", (512, E)),
            })
        assert set(pack.tensors) == set(expected) and len(pack.tensors) == 81
        for name, (quant, shape) in expected.items():
            t = pack.tensors[name]
            assert (t.quant, t.shape) == (quant, shape), name
            assert t.elements == shape[0] * shape[1]
            assert t.nbytes == ((t.elements // 32) * 18 if quant == "q4_0" else t.elements * 4), name
            assert t.data_offset + t.offset + t.nbytes <= pack.size
        cfg = DFlash2Config.from_pack(pack)
        assert (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.inter, cfg.layers, cfg.block, cfg.conv_kernel, cfg.conv_group) == (2048, 16, 2, 6144, 5, 8, 2, 16)
        assert (cfg.rank, cfg.top_k, cfg.window, cfg.mask_token, cfg.head_dim, cfg.vocab) == (256, 16, 2048, 248077, 128, 248320)
        assert cfg.taps == (19, 23, 27, 31, 35) and cfg.target_layers == (20, 24, 28, 32, 36)
        assert cfg.max_draft == 7
        assert pack_tensor_name("blk.4.ffn_conv_base") == "layers.4.mlp_conv.base_kernel"
        norm = NamedPack(pack).vector("output_norm.weight", E)
        assert norm.shape == (E,) and norm.dtype == np.float32
        assert pack.tensors["layers.0.self_attn.q_proj.weight"].shape == (E, E)
    finally:
        pack.close()


def _real_q8_pack_path() -> str:
    cands = []
    if os.environ.get("KYOJIN_DFLASH2_Q8_PACK"):
        cands.append(os.environ["KYOJIN_DFLASH2_Q8_PACK"])
    cands += [
        "/srv/models/chameleon/dflash2/dflash2-q8_0-sel4.pack",
        os.path.expanduser("~/models/chameleon/dflash2/dflash2-q8_0-sel4.pack"),
        os.path.expanduser("~/work/scratch_dflash2/dflash2-q8_0-sel4.pack"),
    ]
    for path in cands:
        if os.path.isfile(path):
            return path
    pytest.skip("real dflash2-q8_0-sel4.pack absent (set KYOJIN_DFLASH2_Q8_PACK)")
    raise AssertionError("unreachable")


def test_real_q8_0_pack_schema_if_present():
    path = _real_q8_pack_path()
    pack = DFlash2Pack(path)
    try:
        assert len(pack.tensors) == 81
        q8 = [t for t in pack.tensors.values() if t.quant == "q8_0"]
        f32 = [t for t in pack.tensors.values() if t.quant == "f32"]
        assert len(q8) == 49 and len(f32) == 32
        for t in q8:
            assert t.elements % 32 == 0 and t.nbytes == (t.elements // 32) * BlockLayout["q8_0"][1], t.name
            assert t.quant == "q8_0"
        for t in f32:
            assert t.nbytes == t.elements * 4, t.name
        cfg = DFlash2Config.from_pack(pack)
        assert (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.inter, cfg.layers, cfg.block) == (2048, 16, 2, 6144, 5, 8)
    finally:
        pack.close()


def test_cpu_reference_forward_greedy_parity_and_protocol(tmp_path):
    pack, embed, head = _build_pack(tmp_path / "tiny.pack")
    try:
        h = DFlash2DraftHead(pack, embed, head)
        assert h.kind == "selector" and h.max_draft == 3
        taps_rng = np.random.default_rng(77)
        taps = taps_rng.normal(0, 0.1, size=(64, 5 * 64)).astype(np.float32)

        d = ContextDrafter(h)
        d.reset([1, 2, 3])
        assert d.propose(3) == []                  # context not fed yet
        d.feed(taps[:2])
        drafts = d.propose(3)
        assert drafts == [0, 0, 0]                 # zero head/codebooks, tie -> lower id 0
        assert d.stats["drafted"] == 3 and d.stats["calls"] == 2
        toks, probs = d.propose_conf(2)
        assert toks == [0, 0] and len(probs) == 2 and all(abs(p - 0.25) < 1e-6 for p in probs)
        more, more_p = d.extend_conf(1)
        assert more == [0] and len(more_p) == 1
        d.push([4])
        assert d.propose(2) == []
        d.feed(taps[2:3], pos0=2)
        assert len(d.propose(2)) == 2

        # greedy parity: spec loop (DFlash2 drafts + target verify) == plain greedy.
        prompt = [1, 2, 3]
        target_len = 12
        plain = prompt + [0] * (target_len - len(prompt))
        d.reset(prompt)
        d.feed(taps[:len(prompt) - 1])
        out = list(prompt)
        accepted = drafted = steps = 0
        while len(out) < len(plain):
            remaining = len(plain) - len(out)
            depth = min(h.max_draft, max(1, remaining))
            ds = d.propose(depth)
            drafted += len(ds)
            k = 0
            for tok in ds:
                if tok == 0:
                    k += 1
                else:
                    break
            accepted += k
            emitted = (ds[:k] + [0])[:remaining]
            pos0 = d.state.n_ctx
            d.push(emitted)
            d.feed(taps[pos0:pos0 + len(emitted)], pos0)
            out.extend(emitted)
            steps += 1
        assert out == plain
        assert drafted > 0 and accepted > 0 and steps >= 2
        assert d.state.n_ctx == len(d.ids) - 1
    finally:
        pack.close()
