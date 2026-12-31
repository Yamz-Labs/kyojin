"""KYOJIN_MLX_STREAM (backends/mlx.py): dtype of the MLX residual stream. fp32 = today's default, bitwise unchanged (the suite's goldens run on it); fp16 = V1
kyojin-mac numerics (V1 served mlx-community packs through mlx-lm, fp16 end to end): an fp16 pack served by V2 in the fp16 arm == the mlx-lm fp16 model.
Per block: embed rows / residual adds / norm outputs in the stream dtype, norms accumulate in fp32 (mx.fast.rms_norm), logits fp32 in the 16-bit arms."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx_lm.models import qwen3  # noqa: E402
from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from mlx_lm.utils import quantize_model, save_config, save_model  # noqa: E402

from kyojin_core.backends.mlx import MLXBackend  # noqa: E402
from tests.mlx.test_mlx_quant_packs import BASE, TOKS, _v2  # noqa: E402

import os  # noqa: E402


def _be(monkeypatch, arm):
    if arm is None:
        monkeypatch.delenv("KYOJIN_MLX_STREAM", raising=False)
    else:
        monkeypatch.setenv("KYOJIN_MLX_STREAM", arm)
    return MLXBackend()


def test_bad_value_refused(monkeypatch):
    with pytest.raises(ValueError, match="KYOJIN_MLX_STREAM"):
        _be(monkeypatch, "fp8").stream


@pytest.mark.parametrize("arm,dt", [(None, "float16"), ("fp32", "float32"), ("fp16", "float16"), ("bf16", "bfloat16")])
def test_blocks_follow_the_arm(monkeypatch, arm, dt):
    be = _be(monkeypatch, arm)
    want = getattr(mx, dt)
    rs = np.random.RandomState(0)
    table = mx.array(rs.normal(0, 1, (32, 64)).astype(np.float32)).astype(mx.bfloat16)
    e = be.embed([3, 5, 7], norm_eps=0.0, table=table)
    assert e.dtype == want and np.array_equal(np.asarray(e.astype(mx.float32)), np.asarray(table[mx.array([3, 5, 7])].astype(want).astype(mx.float32)))
    blk = mx.array(rs.normal(0, 1, (3, 64)).astype(np.float32))                    # a block output in fp32
    s = be.add(e, blk)
    assert s.dtype == want and np.array_equal(np.asarray(s.astype(mx.float32)), np.asarray((e + blk).astype(want).astype(mx.float32)))
    w = mx.array(rs.normal(0, 0.1, (64,)).astype(np.float32)).astype(mx.bfloat16)
    y = be.rmsnorm(s, eps=1e-6, weight=w, weight_offset=1.0)
    w1 = w.astype(mx.float32) + 1.0 if want == mx.float32 else (w + 1.0).astype(want)   # 16-bit arm: offset added in the stored dtype (V1 sanitize)
    ref = mx.fast.rms_norm(s, w1, 1e-6)
    assert y.dtype == ref.dtype and np.array_equal(np.asarray(y.astype(mx.float32)), np.asarray(ref.astype(mx.float32)))
    if want != mx.float32:
        assert y.dtype == want
    wd = mx.array(rs.normal(0, 0.1, (48, 64)).astype(np.float32)).astype(mx.bfloat16)
    o = be._linear(s, wd)
    if want == mx.float16:                                                          # 16-bit stream, bf16 dense weight: no fp32 promotion
        assert o.dtype == mx.float16 and np.array_equal(np.asarray(o), np.asarray((s.astype(mx.bfloat16) @ wd.T).astype(mx.float16)))
    lg = be.lm_head(s, vocab=40, softcap=0.0, weight=wd)
    assert lg.shape == (3, 40) and (lg.dtype == mx.float32 or want == mx.float32)


def test_fp32_arm_is_the_old_code(monkeypatch):
    """default / fp32: every new branch is inert (an fp32 stream; a 16-bit input outside the stream is not touched)"""
    be = _be(monkeypatch, "fp32")
    a = mx.array(np.ones((2, 8), np.float16))
    assert be.add(a, a).dtype == mx.float16                                         # no cast to the stream dtype in the fp32 arm
    w = mx.array(np.ones((8,), np.float32)).astype(mx.bfloat16)
    assert be.rmsnorm(a, eps=1e-6, weight=w).dtype == mx.fast.rms_norm(a, w, 1e-6).dtype


def _fp16_pack(tmp_path):
    mx.random.seed(0)
    cfg = dict(BASE, model_type="qwen3")
    m = qwen3.Model(qwen3.ModelArgs.from_dict(cfg))
    m.set_dtype(mx.float16)
    m, c = quantize_model(m, cfg, group_size=64, bits=4)
    mx.eval(m.parameters())
    save_model(str(tmp_path), m)
    save_config(c, os.path.join(str(tmp_path), "config.json"))
    return m


@pytest.mark.parametrize("chunks", [(9,), (5, 1, 1, 1, 1)], ids=["prefill", "prefill+decode"])
def test_fp16_arm_equals_mlx_lm_fp16(tmp_path, monkeypatch, chunks):
    """V1's numerics: the mlx-lm model in fp16 (what kyojin-mac served for an mlx-community pack) == V2's fp16 arm on the same pack, bitwise"""
    m = _fp16_pack(tmp_path)
    cache, outs, p = make_prompt_cache(m), [], 0
    for n in chunks:
        outs.append(np.asarray(m(mx.array([TOKS[p:p + n]]), cache=cache)[0].astype(mx.float32)))
        p += n
    ref = np.concatenate(outs)
    monkeypatch.setenv("KYOJIN_MLX_STREAM", "fp16")
    got, _ = _v2(str(tmp_path), chunks)
    rel = np.abs(got - ref).max() / np.abs(ref).max()
    assert np.array_equal(got, ref), f"max rel {rel:.3e}"
