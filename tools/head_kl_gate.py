"""Head test helpers: a toy lm_head tensor (bf16 / f16), prompt-like hidden states and the stored-weight backend's cached weight bytes."""
import os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class _T:
    def __init__(self, name, fmt, arr):
        self.name, self.fmt, self.shape, self._a = name, fmt, arr.shape, arr

    def view(self):
        return self._a.view(np.uint8)


def make_head(vocab, hidden, fmt, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(vocab, hidden, generator=g) * (hidden ** -0.5)
    if fmt == "bf16":
        return _T("output.weight", fmt, w.to(torch.bfloat16).view(torch.int16).numpy()), w.to(torch.bfloat16)
    return _T("output.weight", fmt, w.half().numpy()), w.half()


def make_hidden(head_w, n_random, n_prompts, prompt_len, seed=1):
    """random N(0,1) rows + prompt-like rows: smoothed walks over head rows (a tied-embedding stand-in), rmsnorm'd."""
    g = torch.Generator().manual_seed(seed)
    H = head_w.shape[1]
    rnd = torch.randn(n_random, H, generator=g)
    rows = []
    for _ in range(n_prompts):
        ids = torch.randint(0, head_w.shape[0], (prompt_len,), generator=g)
        e = head_w[ids].float()
        e = 0.5 * e + 0.5 * torch.cumsum(e, 0) / torch.arange(1, prompt_len + 1)[:, None]
        rows.append(e)
    p = torch.cat(rows)
    p = p / p.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
    return torch.cat([rnd, p])


def _backend(device):
    from kyojin_core.backend import _REGISTRY
    from kyojin_core.backends.cuda import blocks_exl3_gdn_kda as M
    M.register()
    return _REGISTRY["cuda-glm-qwen"](device)


def _cached(be):
    return sum(v.numel() * v.element_size() for v in be._w.values() if torch.is_tensor(v))
