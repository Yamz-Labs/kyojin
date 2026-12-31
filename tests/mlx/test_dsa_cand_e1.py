"""Prompt chunks of a two-level indexer (mlx_mla_dsa._PromptRows): the block-max and kept-block paths pick the same top-k keys as the full-width
score + candidate mask + top-k. Metal only."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not (mx.metal.is_available() and mx.default_device() == mx.gpu), reason="needs Metal")


@pytest.fixture(autouse=True)
def _gpu(monkeypatch):
    from kyojin_core.ext.mlx import pf_flat, pf_idx_scores
    old = mx.default_device()
    mx.set_default_device(mx.gpu)           # tests/mlx/conftest.py pins cpu; the Metal kernels need the gpu
    for mod in (pf_flat, pf_idx_scores):    # read at import: False when another test file imported them with the cpu as default device
        monkeypatch.setattr(mod, "METAL_OPT", True)
    yield
    mx.set_default_device(old)


def _layer(topk=32, nb=8):
    rng = np.random.default_rng(3)
    w = {"indexer_q_b": mx.array(rng.standard_normal((32 * 128, 96)).astype(np.float16) * 0.1),
         "indexer_proj": mx.array(rng.standard_normal((32, 192)).astype(np.float16) * 0.1)}
    from kyojin_core.backends.mlx_mla_dsa import _MlaDsaAttn
    layer = object.__new__(_MlaDsaAttn)
    layer.__dict__.update(compress_ratio=1, is_kv_source=False, rope_dim=64, compress_theta=160000.0, yarn=(1.0, 32.0, 1.0, 0),
                           idx_n_heads=32, idx_head_dim=128, w=w, idx_scale=(128 ** -0.5) * (32 ** -0.5), is_cand_src=False,
                           uses_cand=True, cand_topk_blocks=nb, cand_block_size=8, idx_topk=topk, eps=1e-6)
    return layer


def _flat_layer(kind, flat=True, topk=64, nb=16):
    ly = _layer(topk, nb)
    ly.layer_idx = {"plain": 0, "source": 1, "consumer": 2}[kind]
    ly.is_cand_src, ly.uses_cand = kind == "source", kind == "consumer"
    if not flat:
        ly._row_kit = lambda q, index_k, weights, start, seqlen, cache: _scan_rows()(ly, q, index_k, weights, ly._lens(start, seqlen), index_k.shape[1], start)
    return ly


def _scan_rows():
    from kyojin_core.backends import mlx_mla_dsa as mod
    from kyojin_core.ext.mlx import pf_idx_scores as DI
    from kyojin_core.graph import mla_dsa as MD
    from kyojin_core.graph.mla_block import scan_rows

    class Scan(mod._PromptRows):
        """the plain scan the flat chain must agree with: every key scored (candidate mask applied), then top-k / candidate blocks"""
        in_blocks = None

        def select(self, score):
            a, T = self.layer, self.q.shape[1]
            idxs = scan_rows(mod._DSA, score, T, lambda t0, s: DI.topk_block(s, self.k))
            mask = lambda t0, s: MD.select_candidate_blocks(mod._DSA, s[None], self.lens[t0:t0 + s.shape[0]], a.cand_topk_blocks, a.cand_block_size)[0]
            return self.seen(idxs), scan_rows(mod._DSA, score, T, mask)[None] if a.is_cand_src else None, None
    return Scan


def _chunk(mod, flat, T=64, start=70000):
    """plain -> source -> consumer on ONE chunk at ~70K keys (ratio 1: the block-max / cand_ids levers engage from 65536 keys), the layers share one cache"""
    rng = np.random.default_rng(11)
    Tc = start + T
    keys = mx.array(rng.standard_normal((1, Tc, 128)).astype(np.float16) * 0.5)
    x = mx.array(rng.standard_normal((1, T, 192)).astype(np.float16))
    qr = mx.array(rng.standard_normal((1, T, 96)).astype(np.float16))
    cache = mod.MlaDsaCache(4, [1, 1, 1, 1], 128)
    cache.index_k = keys
    out = {}
    for kind in ("plain", "source", "consumer"):
        cache.keys[0] = cache.keys[1] = cache.keys[2] = keys
        cache.index_k = keys
        out[kind] = np.array(mod._MlaDsaAttn._run_indexer(_flat_layer(kind, flat), x, qr, None, start, cache))[0]
    return out, cache


def test_flat_chain_selects_the_same_keys_as_the_scan():
    from kyojin_core.backends import mlx_mla_dsa as mod
    from kyojin_core.ext.mlx import pf_flat as PF
    old, _ = _chunk(mod, False)
    h0 = dict(PF.HITS)
    new, cache = _chunk(mod, True)
    for kind in ("plain", "source", "consumer"):
        a, b = old[kind], new[kind]
        assert a.shape == b.shape
        same = np.mean([len(set(x.tolist()) & set(y.tolist())) / len(set(x.tolist()) | set(y.tolist())) for x, y in zip(a, b)])
        assert same > 0.98, (kind, same)                                    # the same top-k sets (ties / -1 padding aside)
    d = {k: v - h0.get(k, 0) for k, v in PF.HITS.items()}
    assert sum(d.values()) >= 1, d   # the levers really ran
    cache.reset_handoff()
    assert cache.cand_ids is None
