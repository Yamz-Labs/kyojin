"""backends/attn_tiled.gqa_attn_tiled: the eager prefill GQA of attn_kernels.attn_gqa (masked QSA, attn_kernels.py:387, and the plain causal
prefill) without the ROCm MATH blow-up. That blow-up is fp32 scores [n_head, T, need] whose shape grows every chunk (allocator fragmentation:
qwen4_exp kv16 98.1 GB reserved for 66 GB allocated at 24K).
- Parity with the current SDPA path, against fp64.
- Peak live transient per call: measured op by op with a dispatch mode. It stays <= one fixed score tile + O(n_head * T * head_dim) state,
  independent of need. The forced-MATH SDPA grows linearly with need.
- Shape stability: the large allocations have a single shape [n_kv, grp * T, tile] whatever need is."""
import math
import weakref

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402
from torch.utils._pytree import tree_flatten  # noqa: E402

from kyojin_core.backends import attn_tiled as AT  # noqa: E402


def tile_bytes(n_head, T, tile):
    """bytes of one fp32 score tile, the bound of the per-call transient"""
    return n_head * T * tile * 4


def rel_rms(a, b):
    a, b = a.double(), b.double()
    return float(((a - b) ** 2).mean().sqrt() / (b ** 2).mean().sqrt())


def case(H, nkv, D, T, need, seed=0, dens=0.3, extra=0):
    g = torch.Generator().manual_seed(seed)
    K = torch.randn(nkv, need + extra, D, generator=g).half()
    V = torch.randn(nkv, need + extra, D, generator=g).half()
    qh = (torch.randn(H, T, D, generator=g) * 2).half()
    pv = torch.arange(need - T, need)
    causal = torch.arange(need)[None] <= pv[:, None]
    m = ((torch.rand(T, need, generator=g) < dens) | (torch.arange(need)[None] == pv[:, None])) & causal
    return qh, K, V, pv, m, causal


def sdpa(qh, K, V, need, mask, dtype=None):
    if dtype is not None:
        qh, K, V = qh.to(dtype), K.to(dtype), V.to(dtype)
    return F.scaled_dot_product_attention(qh[None], K[None, :, :need], V[None, :, :need], attn_mask=mask, enable_gqa=True)[0]


@pytest.mark.parametrize("need,tile", [(48, 512), (512, 512), (700, 512), (1024, 256), (2050, 512), (4100, 1024), (300, 16)])
def test_parity_masked_and_causal_vs_current_sdpa(need, tile):
    H, nkv, D, T = 8, 2, 64, 48
    qh, K, V, pv, m, causal = case(H, nkv, D, T, need, extra=37)
    ref = sdpa(qh, K, V, need, m, torch.float64)
    cur = sdpa(qh, K, V, need, m)                                    # the current path (attn_kernels.py:387)
    got = AT.gqa_attn_tiled(qh, K, V, need, mask=m, tile=tile)
    assert got.shape == (H, T, D) and got.dtype == torch.float16
    assert rel_rms(got, ref) <= max(5e-4, 1.25 * rel_rms(cur, ref)) and rel_rms(got, cur) < 1e-3
    gc = AT.gqa_attn_tiled(qh, K, V, need, qpos=pv, tile=tile)         # the plain prefill path (attn_kernels.py:399, n0 > 0)
    assert rel_rms(gc, sdpa(qh, K, V, need, causal, torch.float64)) < 5e-4
    both = AT.gqa_attn_tiled(qh, K, V, need, mask=m, qpos=pv, tile=tile)
    assert torch.equal(both, got)                                    # m is already causal: qpos adds nothing


def test_first_chunk_is_causal_and_scale():
    H, nkv, D, T = 4, 4, 32, 96                                      # n0 == 0: need == T, MHA (grp 1)
    qh, K, V, _, _, _ = case(H, nkv, D, T, T)
    want = F.scaled_dot_product_attention(qh.double()[None], K.double()[None], V.double()[None], is_causal=True, scale=0.05)[0]
    got = AT.gqa_attn_tiled(qh, K, V, T, qpos=torch.arange(T), scale=0.05, tile=32)
    assert rel_rms(got, want) < 5e-4


def test_mask_layouts_head_dim_broadcast_and_empty_rows():
    H, nkv, D, T, need = 8, 2, 32, 16, 900
    qh, K, V, pv, m, causal = case(H, nkv, D, T, need)
    mh = m[None].repeat(H, 1, 1)
    mh[3] = causal                                                   # one head with its own mask
    want = sdpa(qh, K, V, need, mh, torch.float64)
    assert rel_rms(AT.gqa_attn_tiled(qh, K, V, need, mask=mh, tile=128), want) < 5e-4
    assert rel_rms(AT.gqa_attn_tiled(qh, K, V, need, mask=mh[None], tile=128), want) < 5e-4   # [1, H, T, need]
    row = torch.zeros(1, need, dtype=torch.bool)
    row[0, ::7] = True                                               # [1, need]: same keys for every query
    assert rel_rms(AT.gqa_attn_tiled(qh, K, V, need, mask=row, tile=128), sdpa(qh, K, V, need, row, torch.float64)) < 5e-4
    m2 = m.clone()
    m2[5] = False                                                    # a row with no visible key: 0 (MATH gives NaN), the others unchanged
    got = AT.gqa_attn_tiled(qh, K, V, need, mask=m2, tile=128)
    assert torch.isfinite(got).all() and not got[:, 5].any()
    keep = [i for i in range(T) if i != 5]
    assert rel_rms(got[:, keep], sdpa(qh, K, V, need, m, torch.float64)[:, keep]) < 5e-4
    for bad in (torch.ones(T, need + 1, dtype=torch.bool), torch.ones(3, T, need, dtype=torch.bool), torch.ones(2, 1, T, need, dtype=torch.bool)):
        with pytest.raises(ValueError):
            AT.gqa_attn_tiled(qh, K, V, need, mask=bad)
    with pytest.raises(ValueError):
        AT.gqa_attn_tiled(qh, K, V, need)
    with pytest.raises(ValueError):
        AT.gqa_attn_tiled(qh, K, V, need + 1, qpos=pv)


class LiveBytes(TorchDispatchMode):
    """Peak bytes of storages created during the call and still referenced, checked after every op, plus the shapes of the large ones.
    Inputs (pre-existing storages) are excluded."""

    def __init__(self, inputs, big):
        super().__init__()
        self.skip = {t.untyped_storage().data_ptr() for t in inputs}
        self.live, self.peak, self.big, self.shapes = {}, 0, big, set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor):
                st = t.untyped_storage()
                k, n = st.data_ptr(), st.nbytes()
                if n and k not in self.skip:
                    self.live.setdefault(k, [n, []])[1].append(weakref.ref(t))
                    self.live[k][0] = max(self.live[k][0], n)
                    if n >= self.big:
                        self.shapes.add(tuple(t.shape))
        for k in list(self.live):
            refs = [r for r in self.live[k][1] if r() is not None]
            if refs:
                self.live[k][1] = refs
            else:
                del self.live[k]
        self.peak = max(self.peak, sum(v[0] for v in self.live.values()))
        return out


def measure(fn, inputs, big):
    with LiveBytes(inputs, big) as lb:
        out = fn()
    del out
    return lb.peak, lb.shapes


def test_peak_transient_is_one_tile_independent_of_need():
    H, nkv, D, T, tile = 24, 2, 64, 64, 512                          # qwen4_exp head layout (24 / 2), a small head_dim for CPU speed
    tb = tile_bytes(H, T, tile)
    state = 4 * H * T * D * 4 + 2 * nkv * tile * D * 4 + 4 * T * tile + 32 * H * T * 4
    peaks, shapes, old, causal_peaks = {}, {}, {}, set()
    for need in (2048, 4396, 8269):                                # 2 of them not a multiple of the tile
        qh, K, V, pv, m, _ = case(H, nkv, D, T, need)
        peaks[need], shapes[need] = measure(lambda: AT.gqa_attn_tiled(qh, K, V, need, mask=m, tile=tile), (qh, K, V, pv, m), tb // 4)
        pc, sc = measure(lambda: AT.gqa_attn_tiled(qh, K, V, need, qpos=pv, tile=tile), (qh, K, V, pv, m), tb // 4)
        causal_peaks.add(pc)
        assert pc <= tb + state and sc == shapes[need]
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):                           # what ROCm runs today at attn_kernels.py:387
            old[need], _ = measure(lambda: sdpa(qh, K, V, need, m), (qh, K, V, pv, m), tb // 4)
    allp = list(peaks.values()) + list(causal_peaks)
    assert max(allp) - min(allp) <= 2 * T * tile, (peaks, causal_peaks)   # independent of need, up to the bool masks of the last tile
    assert max(peaks.values()) <= tb + state, (peaks, tb, state)
    assert len({frozenset(s) for s in shapes.values()}) == 1 and (nkv, H // nkv * T, tile) in shapes[2048], shapes
    assert all(math.prod(s) == nkv * H // nkv * T * tile for s in shapes[2048]), shapes   # large = the score tile and its views only
    assert old[8269] > 3.5 * old[2048] and old[2048] > 3 * peaks[2048], (old, peaks)  # the MATH path grows with need


def test_qwen4_exp_bound_and_env(monkeypatch):
    H, T = 24, 1024
    assert tile_bytes(H, T, 2048) == 201326592                    # 192 MiB per call at the default tile, at any ctx
    assert H * T * 24576 * 4 // tile_bytes(H, T, 2048) == 12      # vs one MATH score buffer at 24K
    assert AT.tile_k() == AT.DEFAULT_TILE == 2048
    monkeypatch.setattr(torch.version, "hip", "7.1")
    assert AT.enabled("cuda") and not AT.enabled("cpu")              # on for ROCm devices (Strix gate 30/11)
    monkeypatch.setattr(torch.version, "hip", None)
    assert not AT.enabled("cuda") and not AT.enabled("cpu")          # CUDA keeps its SDPA kernels


def _spy(monkeypatch, on=True):
    calls, real = [], AT.gqa_attn_tiled
    monkeypatch.setattr(AT, "enabled", lambda dev: on)
    monkeypatch.setattr(AT, "gqa_attn_tiled", lambda *a, mask=None, qpos=None, **k: calls.append("mask" if mask is not None else "qpos") or real(*a, mask=mask, qpos=qpos, **k))
    return calls


@pytest.mark.parametrize("kern,tiled", [("RowsKern", True), ("StaticKern", False)])
def test_prompt_rows_take_the_tiles_only_where_the_kernel_set_asks(monkeypatch, kern, tiled):
    from kyojin_core.backends import torch_static_store as SS
    from kyojin_core.graph.gqa_block import fixed_store
    H, KV, D, T = 4, 2, 16, 40                                       # no split-K kernel off an accelerator: the prompt path
    q, k, v = (torch.randn(T, h * D) for h in (H, KV, KV))
    out = {}
    for on in (True, False):
        with monkeypatch.context() as m:
            calls = _spy(m, on)
            st = {"kk": torch.zeros(KV, 64, D, dtype=torch.float16), "vv": torch.zeros(KV, 64, D, dtype=torch.float16), "n": 0}
            a = (st, 0, T, torch.arange(T), H, KV, D)
            ke = getattr(SS, kern)(None, *a)
            out[on] = fixed_store(SS._O, ke, q, k, v, torch.arange(T), n_head=H, n_kv=KV, head_dim=D, window=0, state=st)
            assert calls == (["qpos"] if on and tiled else [])
    assert torch.allclose(out[True].float(), out[False].float(), atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="attn_gqa's own ladder runs on a device")
@pytest.mark.parametrize("masked", [True, False])
def test_attn_gqa_routes_both_eager_prompt_forms_through_the_tiled_path(monkeypatch, masked):
    from kyojin_core.backends.attn_kernels import AttnKernels
    from kyojin_core.backends.torch_ref import TorchRef
    calls = _spy(monkeypatch)
    H, KV, D, T = 8, 4, 128, 40
    q, k, v = (torch.randn(T, h * D, device="cuda").half() for h in (H, KV, KV))
    pos = torch.arange(T, device="cuda")
    allow = pos[None] <= pos[:, None] if masked else None
    type("B", (AttnKernels, TorchRef), {})().attn_gqa(q, k, v, pos, allow, n_head=H, n_kv=KV, head_dim=D, window=0, state={})
    assert calls == ["mask" if masked else "qpos"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_caller_q_is_not_mutated(dtype):
    """an fp32 qh reshapes to a view and .float() returns it as is: the scale must not be applied in place"""
    g = torch.Generator().manual_seed(3)
    qh = torch.randn(4, 6, 16, generator=g).to(dtype)
    K = torch.randn(2, 40, 16, generator=g).half()
    V = torch.randn(2, 40, 16, generator=g).half()
    ref = qh.clone()
    out = AT.gqa_attn_tiled(qh, K, V, 33, qpos=torch.arange(27, 33), tile=16)
    assert torch.equal(qh, ref) and out.dtype == dtype
    again = AT.gqa_attn_tiled(qh, K, V, 33, qpos=torch.arange(27, 33), tile=16)
    assert torch.equal(out, again)                                   # a second call on the same qh gives the same bits
