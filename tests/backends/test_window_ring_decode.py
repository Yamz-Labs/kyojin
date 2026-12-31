# SPDX-License-Identifier: MIT
"""Window decode of several rows a session over a ring: the rows no query sees are left out of the key loop (triton_gqa._gqa_chunk)."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA / ROCm card", allow_module_level=True)

from kyojin_core.backends.torch_static_store import session_table  # noqa: E402
from kyojin_core.backends.triton_gqa import attn_decode_sessions  # noqa: E402

H, KV, D, WINDOW, CAP = 8, 2, 64, 256, 384


@pytest.mark.parametrize("rows", [2, 16])
def test_the_rows_seen_are_those_of_the_window_at_every_place_of_the_ring(rows):
    g = torch.Generator(device="cuda").manual_seed(rows)
    rnd = lambda *s: (torch.randn(*s, generator=g, device="cuda") * 0.5).half()
    # sessions: before the first wrap, then with the dead stretch inside the ring, across its end and at its start
    starts = [40, WINDOW - 3, 2 * CAP + 5, 2 * CAP + 200, 3 * CAP - rows, 5 * CAP - rows // 2]
    N = len(starts)
    Ks, Vs = ([rnd(KV, CAP, D) for _ in range(N)] for _ in "kv")
    stores, sess = session_table([Ks, Vs], Ks[0].device, [CAP] * N)
    q, kn, vn = rnd(N * rows, H * D), rnd(N * rows, KV * D), rnd(N * rows, KV * D)
    pos = torch.tensor([p + r for p in starts for r in range(rows)], device="cuda")
    y = attn_decode_sessions(q, kn, vn, pos, stores, sess, CAP, H, KV, D, window=WINDOW, rows=rows)
    for s, start in enumerate(starts):
        for r in range(rows):
            p = start + r
            seen = [x % CAP for x in range(max(0, p - WINDOW + 1), p + 1)]            # (the store holds the rows written by the call)
            query = q[s * rows + r].view(KV, H // KV, D).float()
            w = torch.softmax(query @ Ks[s][:, seen].float().transpose(1, 2) * D ** -0.5, dim=-1)
            want = (w @ Vs[s][:, seen].float()).reshape(-1)
            assert torch.allclose(y[s * rows + r].float(), want, atol=1e-2, rtol=1e-2), (start, r)
