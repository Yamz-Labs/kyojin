# SPDX-License-Identifier: MIT
"""Many query rows over long stores (triton_gqa._gqa_wide_kernel): a wide tile where all its rows see a chunk of keys whole, narrow ones elsewhere, the bits of
narrow tiles everywhere"""
import dataclasses

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA / ROCm card", allow_module_level=True)

# (rows a session, first position of each session): short beside long, rows astride a longer chunk, a store filled to its last row
CAUSAL = [(16, (5, 300, 9000, 20000)), (16, (1915, 3835, 7675, 15355)), (16, (2550, 5110, 1270, 635)), (16, (20464,)), (32, (18000, 700))]
RING = [(16, (40, 2040, 2559, 7000)), (32, (2 * 2560 - 7, 12345))]                 # window 2048 in a ring of 2560: before the first wrap, astride it, turns later


@pytest.mark.parametrize("n_head,n_kv,hd", [(32, 2, 128), (32, 8, 128), (32, 4, 64)])
@pytest.mark.parametrize("window,rows,starts", [(0, *c) for c in CAUSAL] + [(2048, *c) for c in RING])
@pytest.mark.parametrize("live", ["all", "some"])
def test_wide_tiles_have_the_bits_of_narrow_ones(n_head, n_kv, hd, window, rows, starts, live, monkeypatch):
    from kyojin_core.backends import caps, triton_gqa as G
    from kyojin_core.backends.torch_static_store import session_table
    g = torch.Generator(device="cuda").manual_seed(rows + len(starts))
    rnd = lambda *s: (torch.randn(*s, generator=g, device="cuda") * 0.5).half()             # noqa: E731
    N, cap = len(starts), 2560 if window else 20480
    kv = [[rnd(n_kv, cap, hd) for _ in range(N)] for _ in "kv"]                    # session_table keeps addresses, not the tensors
    stores, tab = session_table(kv, torch.device("cuda"), [cap] * N)
    q, k, v = rnd(N * rows, n_head * hd), rnd(N * rows, n_kv * hd), rnd(N * rows, n_kv * hd)
    pos = torch.tensor([p + r for p in starts for r in range(rows)], device="cuda")
    # drafts of several lengths: whole tiles, tiles with more and with less than half of their rows, a lane nobody reads
    kept = [(rows, rows - 3, 5, 0)[s % 4] if live == "some" else rows for s in range(N)]
    query = None if live == "all" else torch.tensor([p + r if r < n else -1 for p, n in zip(starts, kept) for r in range(rows)], device="cuda")
    own, out, used = caps.build(), {}, []
    if own.attn_wide_rows <= 16:                     # off on this build: the tile is still tried here, so the answer to "may it go on?" is this test
        own = dataclasses.replace(own, attn_wide_rows=64)
    real = G._gqa_wide_kernel
    monkeypatch.setattr(G, "_gqa_wide_kernel", type("Seen", (), {"__getitem__": lambda s, grid: used.append(grid) or real[grid]})())
    for wide in (own.attn_wide_rows, 1 << 20):
        monkeypatch.setattr(caps, "build", lambda *a, w=wide: dataclasses.replace(own, attn_wide_rows=w))
        out[wide] = G.attn_decode_sessions(q, k, v, pos, stores, tab, cap, n_head, n_kv, hd, window=window, rows=rows, query_pos=query)
    assert window or len(used) == (rows * n_head // n_kv >= own.attn_wide_rows)
    a, b = out.values()
    assert torch.isfinite(a).all() and a.any()
    assert torch.equal(a, b), (a - b).abs().max()
