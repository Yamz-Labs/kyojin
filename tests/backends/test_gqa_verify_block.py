# SPDX-License-Identifier: MIT
"""Verify rows over a long store under wide query tiles (caps.verify_block, triton_gqa.attn_static_splitk new_rows): the answer of an fp64 reference, as
close as the 16-row launch it replaces, causal rows and a draft tree's alike"""
import dataclasses

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA / ROCm card", allow_module_level=True)

CAP, HD = 20480, 128


def _reference(q, K, V, pos, anc, grp):
    rows, n0, keys = pos.numel(), int(pos[0]), int(pos[-1]) + 1
    s = torch.einsum("hrd,hkd->hrk", q.double(), K[:, :keys].double()) * HD ** -0.5
    ok = torch.arange(keys, device=q.device)[None, :] <= pos[:, None]
    if anc is not None:
        for t in range(rows):
            ok[t, n0:] = torch.tensor([bool(anc[t] >> j & 1) for j in range(keys - n0)], device=q.device)
    s.masked_fill_(~ok.repeat_interleave(grp, 0)[None], float("-inf"))
    return torch.einsum("hrk,hkd->hrd", s.softmax(-1), V[:, :keys].double())


@pytest.mark.parametrize("n_kv,grp", [(2, 16), (8, 4)])
@pytest.mark.parametrize("rows,n0", [(1, 70), (3, 2500), (5, 9000), (8, 16384), (16, 20464)])
@pytest.mark.parametrize("tree", [False, True])
def test_wide_verify_tiles_are_as_exact_as_narrow_ones(n_kv, grp, rows, n0, tree, monkeypatch):
    from kyojin_core.backends import caps, triton_gqa as G
    g = torch.Generator(device="cuda").manual_seed(rows + n0)
    rnd = lambda *s: (torch.randn(*s, generator=g, device="cuda") * 0.8).half()             # noqa: E731
    K, V, q = rnd(n_kv, CAP, HD), rnd(n_kv, CAP, HD), rnd(n_kv, rows * grp, HD)
    pos = torch.arange(n0, n0 + rows, device="cuda")
    anc, words = None, None
    if tree:                                                                                # two branches under row 0: rows see their own only
        anc = []
        for t in range(rows):
            anc.append((1 << t) | (anc[(t - 1) // 2] if t else 0))
        words = torch.tensor(anc, dtype=torch.int32, device="cuda")
    ref = _reference(q, K, V, pos, anc, grp)
    own, got = caps.build(), {}
    for block in (0, own.verify_block or 128):                                              # off on this build: still tried here, it answers "may it go on?"
        monkeypatch.setattr(caps, "build", lambda *a, b=block: dataclasses.replace(own, verify_block=b))
        got[block] = (G.attn_static_splitk(q, K, V, pos, grp, tree=words, new_rows=True).double() - ref).abs()
    narrow, wide = got.values()
    assert torch.isfinite(wide).all()
    assert wide.max() <= narrow.max() * 1.5 + 1e-4, (narrow.max().item(), wide.max().item())
    assert wide.mean() <= narrow.mean() * 1.1 + 1e-7, (narrow.mean().item(), wide.mean().item())


@pytest.mark.parametrize("cap,at", [(524288, 500000), (600064, 590000), (1048576, 1000000)])
def test_every_key_of_a_long_store_is_attended(cap, at):
    """the live chunks must reach the last key: one key at `at` matches the query and alone has a value"""
    from kyojin_core.backends import triton_gqa as G
    K = torch.zeros(2, cap, HD, device="cuda").half()
    V = torch.zeros_like(K)
    K[:, at, 0], V[:, at, :] = 40.0, 1.0
    q = torch.zeros(1, 32 * HD, device="cuda").half()
    q[:, ::HD] = 8.0
    k = torch.zeros(1, 2 * HD, device="cuda").half()
    y = G.attn_decode_static(q, k, k.clone(), torch.tensor([at + 100], device="cuda"), K, V, 32, 2, HD)
    assert abs(float(y.float().mean()) - 1.0) < 1e-3
