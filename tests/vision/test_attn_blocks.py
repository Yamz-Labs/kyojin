"""Query block size of the vision attention: _SCORE_ELEMS rows when the kernel materializes the scores, FLASH_BLOCK rows when it does not."""
import types

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_vision import towers as TV  # noqa: E402
from kyojin_core.graph import vision as V  # noqa: E402
from kyojin_core.graph import vision_towers as T  # noqa: E402
from kyojin_core.graph.ops import get_ops  # noqa: E402
from tests.vision.test_vision_stepped import FAMILIES  # noqa: E402

FLASH_WIDTHS = {64: 64, 72: 128, 128: 128}


class _CudaTensor(torch.Tensor):
    is_cuda = property(lambda self: True)


def _blocks(run, n, heads=16, hd=72, t=1, dtype=torch.bfloat16):
    """the query rows of every attention call `run(attn, q, k, v)` makes (meta tensors: shapes only, nothing allocated)"""
    q = torch.empty(t, heads, n, hd, dtype=dtype, device="meta").as_subclass(_CudaTensor)
    seen = []
    out = run(lambda q, k, v: (seen.append(q.shape[2]), q)[1], q, q, q)
    assert out.shape == q.shape and sum(seen) == n
    return seen


def _bounded(n, max_block=0, flash=False, **kw):
    return _blocks(lambda attn, q, k, v: V.bounded_attn(get_ops("torch"), attn, q, k, v, max_block, flash), n, **kw)


def test_block_rows_follow_the_kernel():
    assert V.FLASH_BLOCK == 1024
    assert _bounded(4211) == [498] * 8 + [227]                          # 2^25 // (16 heads * 4211 keys)
    assert _bounded(4211, flash=True) == [1024] * 4 + [115]
    assert max(_bounded(16384)) == 128 and max(_bounded(16384, flash=True)) == 1024
    assert max(_bounded(4211, t=2)) == 249 and max(_bounded(4211, t=2, flash=True)) == 1024
    assert max(_bounded(4211, max_block=4096, flash=True)) == 1024
    assert max(_bounded(4211, max_block=300, flash=True)) == 300 and max(_bounded(4211, max_block=300)) == 300
    assert _bounded(900, flash=True) == [900]


@pytest.mark.parametrize("scoped, hd, dtype, rows", [
    (FLASH_WIDTHS, 72, torch.bfloat16, 1024),                           # padded to 128
    (FLASH_WIDTHS, 64, torch.float16, 1024),
    (FLASH_WIDTHS, 96, torch.bfloat16, 498),                            # unchecked width: MATH
    (FLASH_WIDTHS, 72, torch.float32, 498),                             # fp32 operands: MATH
    (None, 72, torch.bfloat16, 498),                                    # flash not scoped
])
def test_torch_tower_blocks_by_what_sdpa_will_take(monkeypatch, scoped, hd, dtype, rows):
    monkeypatch.setattr(TV, "_VISION_FLASH", [scoped])
    tower = TV.VitTower.__new__(TV.VitTower)
    tower.cfg = types.SimpleNamespace(attn_block=4096)

    def run(attn, q, k, v):
        tower.attend = attn
        return tower.attn(q, k, v)

    assert max(_blocks(run, 4211, hd=hd, dtype=dtype)) == rows


def test_cpu_queries_never_count_as_flash(monkeypatch):
    monkeypatch.setattr(TV, "_VISION_FLASH", [FLASH_WIDTHS])
    assert not TV.TorchLeaf().flash(torch.zeros(1, 1, 2, 128, dtype=torch.bfloat16))


@pytest.mark.parametrize("family", ["vit", "patch_merger", "window"])      # halfrope multiplies out its own scores: never flash
def test_every_sdpa_tower_asks_its_leaf_and_the_rows_do_not_change(tmp_path, monkeypatch, family):
    tower, args, _, tensors = FAMILIES[family](tmp_path)
    blocks, real = [], V.query_blocks
    monkeypatch.setattr(V, "query_blocks", lambda o, attn, q, k, v, block: (blocks.append(block), real(o, attn, q, k, v, block))[1])
    monkeypatch.setattr(V, "_SCORE_ELEMS", 1)                           # the math cap: one row per call
    want = [x.clone() for x in tensors(tower.encode(*args))]
    assert set(blocks) == {1}
    blocks.clear()
    monkeypatch.setattr(V, "FLASH_BLOCK", 3)
    monkeypatch.setattr(type(tower), "flash", lambda self, q: True)
    monkeypatch.setattr(type(tower), "sdpa", T.VisionLeaf.sdpa)        # the CPU product: the torch sdpa would now take its GPU branch
    got = tensors(tower.encode(*args))
    assert set(blocks) == {3}
    assert len(got) == len(want) and all(torch.allclose(a.float(), b.float(), atol=1e-4) for a, b in zip(got, want))
