"""NVIDIA lossless compressed NVFP4 scales (modelopt `weight_scale_encoding` csf / csf_32x2_v1, e.g. GLM-5.3-Flash-FP4-Local experts) on the V2
generic MLX provider: `<p>.weight_scale.<stream>` tensors show as one F8_E4M3 `<p>.weight_scale`, decoded by the vendored V1 decoder (ext/mlx/csf_scale.py).
Golden: a modelopt NVFP4 linear whose scales are CSF-encoded (both encodings, with exceptions) binds to the SAME Pack and the same output as the
plain-scale linear, and equals the V1 path (vendor_input.Checkpoint + foreign_linear.st_linear_pack on the plain-scale files)."""
import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.weights import csf_scale as CS  # noqa: E402
from kyojin_core.ext.mlx import foreign_linear as FL  # noqa: E402
from kyojin_core.weights import vendor_input as VI  # noqa: E402
from kyojin_core.backends.mlx_pack_backend import MlxPackWeights  # noqa: E402
from tests.weights.synth import write_st  # noqa: E402

N, K = 64, 256


def enc_csf(s):
    """inverse of csf_scale._decode_csf: fixed [rows/16, 16 + cols/2] (16 row bases + packed nibbles), exceptions u32 (byte << 24 | flat position)"""
    rows, cols = s.shape
    base = np.minimum(s.min(1), 240).astype(np.uint8)
    d = s.astype(np.int64) - base[:, None]
    exc = np.flatnonzero((d > 15).ravel())
    code = np.where(d > 15, 0, d).astype(np.uint8)
    fixed = np.concatenate([base.reshape(rows // 16, 16), (code[:, 0::2] | (code[:, 1::2] << 4)).reshape(rows // 16, 8 * cols)], 1)
    return {"nvfp4_csf_fixed": fixed.astype(np.uint8), "nvfp4_csf_exceptions": ((s.ravel()[exc].astype(np.uint32) << 24) | exc.astype(np.uint32))}


def enc_csf32(s):
    """inverse of csf_scale._decode_csf_32x2: row bases, nibbles in 32x2-block cell order, per-page exception index, u16 exceptions (byte << 8 | pos)"""
    rows, cols = s.shape
    r0, c0, width, page, cells = CS._csf32_blocks(rows, cols)
    base = np.minimum(s.min(1), 240).astype(np.uint8)
    flat = s.ravel().astype(np.int64)
    d = flat[cells] - base[cells // cols]
    code = np.where(d > 15, 0, d).astype(np.uint8)
    packed = (code[0::2] | (code[1::2] << 4)).astype(np.uint8)
    words, ends = [], []
    for b in range(r0.size):
        for i in range(32):
            for j in range(int(width[b])):
                v = int(flat[(r0[b] + i) * cols + c0[b] + j])
                if v - int(base[r0[b] + i]) > 15:
                    words.append((v << 8) | (2 * i + j))
        ends.append(len(words))
    num_pages = int(page[-1]) + 1
    ends = np.array(ends, np.int64)
    starts = np.concatenate(([0], ends[:-1]))
    first = np.flatnonzero(np.diff(page, prepend=-1))
    origins = (2 * starts[first]).astype(np.uint32)
    index = np.zeros(r0.size + num_pages, np.int64)
    for b in range(r0.size):
        index[b + page[b] + 1] = ends[b] - starts[first[page[b]]]
    return {"csf32_bases": base, "csf32_codes": packed, "csf32_page_bases": origins, "csf32_offsets": index.astype(np.uint16),
            "csf32_exceptions": np.array(words, np.uint16)}


_TAG = {np.dtype(np.uint8): "U8", np.dtype(np.uint16): "U16", np.dtype(np.uint32): "U32"}


def _scales(rs):
    s = rs.randint(0x28, 0x38, (N, K // 16)).astype(np.uint8)
    s[rs.rand(N, K // 16) < 0.05] = 0x7E                                # outliers -> CSF exceptions
    s[3, :] = 0x30                                                       # a flat row
    return s


def _write(tmp_path, scale_enc):
    rs = np.random.RandomState(11)
    w = rs.randint(0, 256, (N, K // 2)).astype(np.uint8)
    s = _scales(rs)
    p = "model.layers.0.mlp.up_proj"
    t = {f"{p}.weight": ("U8", (N, K // 2), w.tobytes()), f"{p}.weight_scale_2": ("F32", (1,), np.float32([0.0037]).tobytes()),
         "model.layers.0.input_layernorm.weight": ("F32", (K,), np.ones(K, np.float32).tobytes())}
    if scale_enc is None:
        t[f"{p}.weight_scale"] = ("F8_E4M3", s.shape, s.tobytes())
    else:
        for k, a in (enc_csf if scale_enc == "csf" else enc_csf32)(s).items():
            t[f"{p}.weight_scale.{k}"] = (_TAG[a.dtype], a.shape, a.tobytes())
    tmp_path.mkdir(exist_ok=True)
    write_st(str(tmp_path / "model.safetensors"), t)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "toy"}))
    return str(tmp_path), s


@pytest.mark.parametrize("enc", ["csf", "csf_32x2_v1"])
def test_encoders_round_trip_through_the_vendored_decoder(enc):
    s = _scales(np.random.RandomState(5))
    streams = (enc_csf if enc == "csf" else enc_csf32)(s)
    assert np.array_equal(CS.decode_csf_scale(enc, streams), s)
    assert streams[CS.CSF_SCALE_ENCODINGS[enc][0][-1]].size > 0             # the golden exercises exceptions


def _pack_and_out(path):
    W = MlxPackWeights(path)
    name = "model.layers.0.mlp.up_proj.weight"
    c, pk = W.st_linear_pack(W.ws.get(name))
    x = mx.array(np.random.RandomState(2).normal(0, 1, (3, K)).astype(np.float16))
    return W, c, pk, np.asarray(W(name)(x).astype(mx.float32))


@pytest.mark.parametrize("enc", ["csf", "csf_32x2_v1"])
def test_csf_scales_bind_as_the_plain_scale_linear_and_as_v1(tmp_path, enc):
    plain, s = _write(tmp_path / "plain", None)
    comp, _ = _write(tmp_path / "comp", enc)
    _, c0, p0, y0 = _pack_and_out(plain)
    W, c1, p1, y1 = _pack_and_out(comp)
    assert c0["fmt"] == c1["fmt"] == "nvfp4"
    assert W.bound["model.layers.0.mlp.up_proj.weight"].startswith("foreign-st-nvfp4")
    ck = W._st_checkpoint()
    assert ck.raw("model.layers.0.mlp.up_proj.weight_scale")[0] == "F8_E4M3"
    assert np.array_equal(ck.raw("model.layers.0.mlp.up_proj.weight_scale")[2], s)
    assert ck.info()["model.layers.0.mlp.up_proj.weight_scale"] == ("F8_E4M3", s.shape)   # header view: shape before any decode
    _same_pack(p0, p1)
    assert np.array_equal(y0, y1)                                                         # bitwise: same scales, same Pack
    v1 = VI.Checkpoint(plain)                                                             # V1 path on the plain-scale files
    pre = "model.layers.0.mlp.up_proj"
    cv = VI.classify_linear(v1.info(), pre)
    pv = FL.st_linear_pack(v1, cv, VI._config_block(v1.config), pre)
    assert cv["fmt"] == c1["fmt"]
    _same_pack(pv, p1)


def _same_pack(a, b):
    assert (a.fmt, a.n, a.k) == (b.fmt, b.n, b.k)
    assert np.array_equal(np.asarray(a.qs), np.asarray(b.qs))
    assert (a.meta is None) == (b.meta is None) and (a.meta is None or np.array_equal(np.asarray(a.meta), np.asarray(b.meta)))
    assert np.array_equal(np.asarray(a.gscale), np.asarray(b.gscale))


def test_csf_streams_are_not_loose_weights(tmp_path):
    comp, _ = _write(tmp_path / "comp", "csf_32x2_v1")
    W = MlxPackWeights(comp)
    assert "model.layers.0.mlp.up_proj.weight_scale" in W._st_checkpoint().info()


@pytest.mark.parametrize("enc", ["csf", "csf_32x2_v1"])
def test_csf_scales_read_through_the_common_source(tmp_path, enc):
    """no backend involved: the source shows one plain weight_scale, so the shared NVFP4 composite (the torch loader's) equals the plain file's"""
    from kyojin_core.weights import nvfp4, open_weights
    name, out = "model.layers.0.mlp.up_proj.weight", []
    for sub, e in (("plain", None), ("comp", enc)):
        path, _ = _write(tmp_path / sub, e)
        ws = open_weights(path)
        assert not [n for n in ws.names() if ".weight_scale." in n]
        t = nvfp4.composite(ws, ws.get(name))
        assert t is not None and t.fmt == "nvfp4"
        out.append(np.concatenate([v for _, v in nvfp4.chunks(t)]))
    assert np.array_equal(*out)
