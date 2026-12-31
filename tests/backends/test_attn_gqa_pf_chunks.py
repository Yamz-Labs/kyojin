"""attn_gqa prefill chunks after the first on CUDA (attn_kernels.AttnKernels over the static fp16 KV): the plain causal chunk (lower-right causal
SDPA bias) and the QSA block-top-k chunk (triton_qsa_prefill) against TorchRef's growing-cache reference, chunk by chunk."""
import math

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA only", allow_module_level=True)
from kyojin_core.backends.torch_block_ops import TorchBlockOps  # noqa: E402
from kyojin_core.graph.qsa_allow import BlockRows  # noqa: E402
from kyojin_core.backends import triton_qsa_prefill as QP  # noqa: E402
from kyojin_core.backends.attn_kernels import AttnKernels  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402


class Fast(AttnKernels, TorchRef):
    pass


H, KV, HD = 16, 2, 256
HIP = bool(getattr(torch.version, "hip", None))       # ROCm: its own QSA prefill kernel (qsa_pf_wmma) and the bool mask, not lower-right SDPA


def _chunks(sizes, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    out, n = [], 0
    for T in sizes:
        q = torch.randn(T, H * HD, device="cuda", generator=g).half()
        k = torch.randn(T, KV * HD, device="cuda", generator=g).half()
        v = torch.randn(T, KV * HD, device="cuda", generator=g).half()
        out.append((q, k, v, torch.arange(n, n + T, device="cuda")))
        n += T
    return out


def _qsa_allow(pos, n_tot, r, btk, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    P = n_tot // r
    q_ends = pos + 1
    cc = ((q_ends - 1) // r)[:, None]
    sc = torch.rand(pos.numel(), P, device="cuda", generator=g).masked_fill(torch.arange(P, device="cuda")[None, :] >= cc, -math.inf)
    return BlockRows(TorchBlockOps("cuda"), sc.topk(min(btk, P), dim=1).indices, q_ends, P, r, btk)


@pytest.mark.parametrize("qsa", [False, True])
def test_second_chunks_match_reference(qsa, monkeypatch):
    fast, ref = Fast(), TorchRef()
    sf, sr = {}, {}
    kw = dict(n_head=H, n_kv=KV, head_dim=HD, window=0)
    calls, real = [], QP.prefill
    monkeypatch.setattr(QP, "prefill", lambda *a, **k: calls.append(1) or real(*a, **k))
    for i, (q, k, v, pos) in enumerate(_chunks([96, 160, 200], seed=11)):
        allow = _qsa_allow(pos, int(pos[-1]) + 1, 4, 32, seed=i) if (qsa and i) else None
        calls.clear()
        a = fast.attn_gqa(q, k, v, pos, allow, state=sf, **kw).float()
        b = ref.attn_gqa(q.float(), k.float(), v.float(), pos, None if allow is None else allow.to_dense_mask(int(pos[-1]) + 1),
                         state=sr, **kw).float()
        assert (a - b).abs().max().item() < 5e-3, (i, (a - b).abs().max().item())
        assert HIP or bool(calls) == bool(qsa and i), "the gathered QSA kernel runs on (and only on) the selected chunks"


@pytest.mark.parametrize("win,ts", [(16, [70, 1, 1, 1, 1, 4, 1]), (8, [40, 3, 1, 1]), (64, [1100, 1, 2])])
@pytest.mark.parametrize("dt", [torch.float16, torch.float32])
def test_window_gqa_matches_reference(win, ts, dt):
    """sliding-window attn_gqa (the torch fallback: prefill chunk, T=1 decode, verify rows) matches TorchRef\'s windowed cache."""
    fast, ref = Fast(), TorchRef()
    sf, sr = {}, {}
    kw = dict(n_head=H, n_kv=KV, head_dim=HD, window=win)
    g = torch.Generator(device="cuda").manual_seed(5)
    n = 0
    for i, T in enumerate(ts):
        q = torch.randn(T, H * HD, device="cuda", generator=g).to(dt)
        k = torch.randn(T, KV * HD, device="cuda", generator=g).to(dt)
        v = torch.randn(T, KV * HD, device="cuda", generator=g).to(dt)
        pos = torch.arange(n, n + T, device="cuda")
        n += T
        a = fast.attn_gqa(q, k, v, pos, state=sf, **kw).float()
        qr = q.float() if dt == torch.float32 else q
        b = ref.attn_gqa(qr, k.float() if dt == torch.float32 else k, v.float() if dt == torch.float32 else v, pos, state=sr, **kw).float()
        tol = 2e-3 if dt == torch.float16 else 1e-5
        assert (a - b).abs().max().item() < tol, (i, (a - b).abs().max().item())


@pytest.mark.parametrize("dt", [torch.float16, torch.float32])
def test_window_gqa_glimmer_shape(dt):
    """the dense 30B sliding-window layout (32 heads / 2 kv / hd 128 / window 2048): window decode + prefill chunks == TorchRef."""
    H2, KV2, HD2, WIN = 32, 2, 128, 2048
    fast, ref = Fast(), TorchRef()
    sf, sr, kw = {}, {}, dict(n_head=H2, n_kv=KV2, head_dim=HD2, window=WIN)
    g = torch.Generator(device="cuda").manual_seed(13)
    n = 0
    for i, T in enumerate([2600, 1, 1, 3, 1]):
        q = torch.randn(T, H2 * HD2, device="cuda", generator=g).to(dt)
        k = torch.randn(T, KV2 * HD2, device="cuda", generator=g).to(dt)
        v = torch.randn(T, KV2 * HD2, device="cuda", generator=g).to(dt)
        pos = torch.arange(n, n + T, device="cuda")
        n += T
        a = fast.attn_gqa(q, k, v, pos, state=sf, **kw).float()
        qr = q.float() if dt == torch.float32 else q
        b = ref.attn_gqa(qr, k.float() if dt == torch.float32 else k, v.float() if dt == torch.float32 else v, pos, state=sr, **kw).float()
        tol = 2e-3 if dt == torch.float16 else 1e-5
        assert (a - b).abs().max().item() < tol, (i, (a - b).abs().max().item())
