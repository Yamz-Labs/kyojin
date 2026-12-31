"""MLX rope_heads with mrope rows (vision/mrope.py API): text rows are bitwise today's rope; image rows match the HF interleaved mrope."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from kyojin_core.backends.mlx_sparse_mla import SparseMlaBlocks                       # noqa: E402
from kyojin_core.graph.mrope import freq_axes                                    # noqa: E402

H, HD, DIMS, BASE, SEC = 4, 256, 64, 10000000.0, [11, 11, 10]                       # Qwen3.5 27B: head 256, partial 0.25, theta 1e7


def _x(T, seed=0):
    rng = np.random.default_rng(seed)
    return mx.array(rng.standard_normal((T, H * HD)).astype(np.float32)).astype(mx.bfloat16)


def _hf_ref(x, rope_pos):
    """transformers Qwen3-VL / 3.5: inv_freq per axis, apply_interleaved_mrope, rotate_half on the first DIMS features (fp32)"""
    xf = np.array(x.astype(mx.float32)).reshape(x.shape[0], H, HD)
    inv = 1.0 / (BASE ** (np.arange(0, DIMS, 2, dtype=np.float64) / DIMS))
    fr = rope_pos[:, :, None].astype(np.float64) * inv[None, None]                # [3, T, half]
    ft = fr[0].copy()
    for dim, off in ((1, 1), (2, 2)):
        idx = slice(off, SEC[dim] * 3, 3)
        ft[..., idx] = fr[dim, ..., idx]
    emb = np.concatenate([ft, ft], -1)
    c, s = np.cos(emb)[:, None], np.sin(emb)[:, None]
    r = xf[..., :DIMS]
    rh = np.concatenate([-r[..., DIMS // 2:], r[..., :DIMS // 2]], -1)
    out = xf.copy()
    out[..., :DIMS] = r * c + rh * s
    return out.reshape(x.shape[0], -1)


def test_axes_interleaved_and_sections():
    ax = np.array(freq_axes(SEC, True, 32))
    assert list(ax[:6]) == [0, 1, 2, 0, 1, 2] and ax[30] == 0 and ax[31] == 1 and ax[29] == 2
    assert (ax == 1).sum() == 11 and (ax == 2).sum() == 10
    assert freq_axes([2, 3, 3], False, 8) == [0, 0, 1, 1, 1, 2, 2, 2]


@pytest.mark.parametrize("delta", [0, -37])
def test_text_rows_bitwise(delta):
    b = SparseMlaBlocks()
    T, p0 = 9, 120
    x = _x(T)
    pos = mx.arange(p0, p0 + T, dtype=mx.int32)
    kw = dict(dims=DIMS, base=BASE, head_dim=HD, mode="neox")
    ref = np.array(b.rope_heads(x, pos + delta, **kw).astype(mx.float32))
    rows = mx.broadcast_to((pos + delta)[None], (3, T))                            # vision.mrope.text_rows on the device
    got = np.array(b.rope_heads(x, pos, rows, mrope_section=SEC, **kw).astype(mx.float32))
    host = np.array(b.rope_heads(x, pos, np.broadcast_to(np.arange(p0, p0 + T) + delta, (3, T)), mrope_section=SEC, **kw).astype(mx.float32))
    assert np.array_equal(got, ref) and np.array_equal(host, ref)


def test_image_rows_match_hf():
    from kyojin_core.vision import mrope
    T = 18
    pos, delta = mrope.rope_index(T, [(3, (1, 6, 8))], 2)                      # 3 x 4 image grid at row 3
    assert delta < 0
    x = _x(T, 1)
    got = np.array(SparseMlaBlocks().rope_heads(x, mx.arange(T), pos, dims=DIMS, base=BASE, head_dim=HD, mode="neox", mrope_section=SEC).astype(mx.float32))
    ref = _hf_ref(x, pos)
    plain = np.array(SparseMlaBlocks().rope_heads(x, mx.arange(T), dims=DIMS, base=BASE, head_dim=HD, mode="neox").astype(mx.float32))
    assert np.abs(plain - ref).max() > 0.1                                        # the image rows really differ from 1-D rope
    assert np.abs(got - ref).max() < 0.03                                         # bf16 output
    b = SparseMlaBlocks()
    b._mrope_prompt = True                                                       # graph_hook hands prompt rows over as a device array
    dev = np.array(b.rope_heads(x, mx.arange(T), mx.array(pos), dims=DIMS, base=BASE, head_dim=HD, mode="neox", mrope_section=SEC).astype(mx.float32))
    assert np.array_equal(dev, got)
    same = np.array(x.astype(mx.float32)).reshape(T, H, HD)
    assert np.array_equal(got.reshape(T, H, HD)[..., DIMS:], same[..., DIMS:])  # the unrotated features pass through


class _G:
    inputs = ("tokens", "pos", "rope_pos")
    nodes = ()


class _Ex:
    """Executor.run's dispatch (graph.exec) over a recorder: logits = per-row sum of the rope rows it got"""
    vision = None
    _rope_in = True

    def __init__(self):
        self.g, self.state, self.seen, self.patch, self._node_aware = _G(), {"s": mx.zeros((1,))}, [], {}, False

        class Be:
            _mrope_prompt = False
        self.be = Be()

    def run(self, **inputs):
        from kyojin_core.vision.graph_hook import run_with_context
        if self.vision is not None or "rope_pos" not in inputs:
            return run_with_context(self, self._plain, inputs)
        return self._plain(**inputs)

    def _plain(self, tokens, pos, head_rows="last", rope_pos=None):
        if self.be._mrope_prompt:                                             # prompt rows of an image request (eager): recorded
            self.seen.append(np.array(rope_pos))
        r = rope_pos if isinstance(rope_pos, mx.array) else mx.array(np.asarray(rope_pos))
        return {"logits": mx.broadcast_to(r.astype(mx.float32).sum(0)[:, None], (tokens.shape[0], 4))}


@pytest.mark.parametrize("compile", [False, True])
def test_stepper_rope_rows_through_the_hook(compile):
    """prompt rows get the prompt's mrope ids (graph_hook, per piece), decode rows pos + delta; a compiled step takes the rows as a program
    input, so the next request's delta (here: none) is not a traced constant"""
    from kyojin_core.backends.mlx_stepper import Stepper
    from kyojin_core.vision import mrope
    from kyojin_core.vision.graph_hook import VisionRun
    ex = _Ex()
    st = Stepper(ex, chunk=4, compile=compile)
    assert st._rope
    pos, delta = mrope.rope_index(10, [(2, (1, 4, 6))], 2)                      # 2 x 3 image at rows 2..7
    ex.vision = VisionRun([], mrope.PromptRope(pos), start=0, end=10)
    st.prefill(list(range(10)))
    assert [r.tolist() for r in ex.seen] == [pos[:, 0:4].tolist(), pos[:, 4:8].tolist(), pos[:, 8:10].tolist()]
    assert ex.vision.delta == delta == -3
    snap = st.snapshot()
    for k in range(3):
        assert np.array(st.step([1]))[-1, 0] == 3 * (10 + k + delta)
    ex.vision = None                                                             # next request: text
    st.restore(snap)
    assert np.array(st.step([1]))[-1, 0] == 3 * 10
