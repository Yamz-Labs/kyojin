# SPDX-License-Identifier: MIT
"""DSpark block pass, launch-lean form (_block): the rotary table once per draft, q / k normed + rotated together, one context mask per layer
kind, a global layer attending over its cache in place (the block's K / V written at their own free slots pos .. pos + B - 1) instead of a
concatenated copy of the whole context, residual projections widened by the add, fused RMSNorm where torch has it. Checked against a plain
reference of the block (concatenated context, per-op as written in the model): same hidden rows, same drafts; the context state the next
observe() builds on is untouched; a device-tensor anchor (a captured draft) equals the host int."""
import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as Fn  # noqa: E402

from kyojin_core.graph import ops  # noqa: E402
from kyojin_core.spec.heads import markov_rnn_head as DR  # noqa: E402
from tests.spec import test_dspark_rnn_gqa as G  # noqa: E402


def _rms_ref(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _rope_ref(x, theta, pos):
    hd = x.shape[-1]
    inv = theta ** (-torch.arange(0, hd, 2, dtype=torch.float32) / hd)
    ang = pos.float()[:, None] * inv[None]
    c, s = ang.cos()[:, None], ang.sin()[:, None]
    x1, x2 = x[..., :hd // 2].float(), x[..., hd // 2:].float()
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def block_ref(h, s, anchor, pos, rows):
    """the block as the model writes it: context K / V concatenated with the block's, each query head on its KV head (repeat)"""
    B, NH, NKV, HD = h.block, h.NH, h.NKV, h.HD
    qd, kvd = NH * HD, NKV * HD
    mm = lambda x, w: Fn.linear(x.to(w.dtype), w).float()             # noqa: E731
    x = torch.cat([h._embed(torch.tensor([anchor])), h.mask_embed[None].expand(B - 1, h.H)], 0)
    bp = torch.arange(pos, pos + B, dtype=torch.float32)
    for l, ly in enumerate(h.layers):
        qkv = mm(_rms_ref(x, ly["inn"], h.eps), ly["wqkv"])
        q = _rope_ref(_rms_ref(qkv[:, :qd].reshape(B, NH, HD), ly["qn"], h.eps), h.theta, bp).to(torch.bfloat16)
        k = _rope_ref(_rms_ref(qkv[:, qd:qd + kvd].reshape(B, NKV, HD), ly["kn"], h.eps), h.theta, bp).to(torch.bfloat16)
        v = qkv[:, qd + kvd:].reshape(B, NKV, HD).to(torch.bfloat16)
        if ly["local"]:
            ck, cv, kp = s.k[l], s.v[l], s.kpos[l]
            bad = (kp > pos + B - 1) | ((kp < pos) & ((pos - kp) > h.window))
        else:
            ck, cv, kp = s.k[l][:pos], s.v[l][:pos], s.kpos[l][:pos]
            bad = kp > pos + B - 1
        kk, vv = torch.cat([ck, k]), torch.cat([cv, v])
        bad = torch.cat([bad, torch.zeros(B, dtype=torch.bool)])
        rep = NH // NKV
        kh, vh = kk.transpose(0, 1).repeat_interleave(rep, 0)[None], vv.transpose(0, 1).repeat_interleave(rep, 0)[None]
        mask = torch.zeros(bad.shape[0], dtype=torch.bfloat16).masked_fill(bad, -1e9)
        o = Fn.scaled_dot_product_attention(q.transpose(0, 1)[None], kh, vh, attn_mask=mask[None, None, None, :].expand(1, 1, B, -1), scale=h.scale)
        x = x + mm(o[0].transpose(0, 1).reshape(B, qd), ly["wo"])
        gu = mm(_rms_ref(x, ly["post"], h.eps), ly["wgu"])
        x = x + mm(Fn.silu(gu[:, :h.ff]) * gu[:, h.ff:], ly["wd"])
    hid = _rms_ref(x, h.norm_w, h.eps)
    return hid, h._head_raw(hid[1:rows + 1].contiguous()) + h.c0


CASES = [(4, 2, 3), (4, 2, 20), (4, 1, 9), (4, 4, 41)]                # GQA / MQA / MHA, inside and past the local window (4)


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("nh, nkv, n_ctx", CASES)
def test_block_equals_the_reference(monkeypatch, fused, nh, nkv, n_ctx):
    monkeypatch.setattr(ops, "_FUSED_RMS", fused and hasattr(Fn, "rms_norm"))
    h = G._head(nh, nkv, seed=n_ctx)
    d = G._drafter(h, n_ctx)
    pos = len(d.ids) - 1
    hid_r, base_r = block_ref(h, d.state, d.ids[-1], pos, G.BLOCK - 1)
    c = h._block(d.state, d.ids[-1], pos, G.BLOCK - 1)
    assert torch.allclose(c["hid"], hid_r, atol=1e-4, rtol=1e-4), (c["hid"] - hid_r).abs().max()
    assert torch.allclose(c["base"], base_r, atol=1e-3, rtol=1e-3)
    assert torch.equal(c["base"].argmax(-1), base_r.argmax(-1))


@pytest.mark.parametrize("nh, nkv, n_ctx", CASES)
def test_block_leaves_the_context_as_it_found_it(nh, nkv, n_ctx):
    h = G._head(nh, nkv, seed=1)
    d = G._drafter(h, n_ctx)
    pos = len(d.ids) - 1
    st = d.state
    before = [(k[:pos].clone(), v[:pos].clone(), kp[:pos].clone()) if not ly["local"] else (k.clone(), v.clone(), kp.clone())
              for k, v, kp, ly in zip(st.k, st.v, st.kpos, h.layers)]
    a = h._block(st, d.ids[-1], pos, G.BLOCK - 1)
    b = h._block(st, d.ids[-1], pos, G.BLOCK - 1)                     # a second draft at the same point: same rows
    assert torch.equal(a["hid"], b["hid"])
    for (k0, v0, p0), k, v, kp, ly in zip(before, st.k, st.v, st.kpos, h.layers):
        n = k0.shape[0]
        assert torch.equal(k[:n], k0) and torch.equal(v[:n], v0) and torch.equal(kp[:n], p0)   # only the free slots >= pos were written


def test_device_tensor_anchor_equals_host_int():
    h = G._head(4, 2, seed=5)
    d = G._drafter(h, 9)
    pos = len(d.ids) - 1
    a = h._block(d.state, d.ids[-1], pos, 3)
    b = h._block(d.state, torch.tensor([d.ids[-1]]), pos, 3)
    assert torch.equal(a["hid"], b["hid"]) and torch.equal(a["base"], b["base"]) and int(b["prev"]) == d.ids[-1]


def test_draft_then_feed_then_draft_matches_a_fresh_head():
    """the block's scratch K / V in the free slots never leak into a later draft: draft, accept rows (observe overwrites them), draft again
    == the same history drafted by a head that never drafted before"""
    h = G._head(4, 2, seed=7)
    d1 = G._drafter(h, 12)
    d1.propose(G.BLOCK - 1)
    g = torch.Generator().manual_seed(3)
    extra = torch.randn(3, 2 * G.H, generator=g)
    d1.feed(extra)
    d1.push([5, 6, 7])
    got = d1.propose(G.BLOCK - 1)
    h2 = G._head(4, 2, seed=7)
    d2 = G._drafter(h2, 12)
    d2.feed(extra)
    d2.push([5, 6, 7])
    assert got == d2.propose(G.BLOCK - 1)


def test_block_and_chain_never_read_back_to_the_host():
    """a captured draft (HIP / CUDA graph) cannot read a device value back: no item() / 0-d tensor index (aten._local_scalar_dense) in the
    block pass nor in the chain (BLK-ROCM --graph: 'operation not permitted when stream is capturing' at the chain's w1[prev])"""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Reads(TorchDispatchMode):
        n = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func.overloadpacket.__name__ == "_local_scalar_dense":
                Reads.n += 1
            return func(*args, **(kwargs or {}))

    h = G._head(4, 2, seed=9)
    d = G._drafter(h, 9)
    pos = len(d.ids) - 1
    a = torch.tensor([d.ids[-1]])
    with torch.no_grad(), Reads():
        c = h._block(d.state, a, pos, G.BLOCK - 1)
        toks, ps = h._chain(d.state, c, G.BLOCK - 1)
    assert Reads.n == 0
    assert [int(t) for t in toks] == h.draft(d.state, d.ids[-1], pos, G.BLOCK - 1)


def test_projections_go_through_the_backend_linear(monkeypatch):
    """every block / chain projection of a device draft runs on the pack backend's linear (ROCm: the decode GEMV kernels for <= 8 rows),
    same drafts; a CPU tensor: F.linear"""
    seen = []

    class Be:
        def linear(self, x, *, weight, bias=None):
            seen.append((tuple(x.shape), tuple(weight.shape), x.dtype))
            return Fn.linear(x, weight, bias)

    h = G._head(4, 2, seed=11)
    d = G._drafter(h, 9)
    pos = len(d.ids) - 1
    want = h.draft(d.state, d.ids[-1], pos, G.BLOCK - 1)
    assert not seen
    h.be = Be()
    assert h.draft(d.state, d.ids[-1], pos, G.BLOCK - 1) == want and not seen      # CPU rows: F.linear
    monkeypatch.setattr(DR, "_be_dev", lambda x: True)
    assert h.draft(d.state, d.ids[-1], pos, G.BLOCK - 1) == want
    shapes = {w for _, w, _ in seen}
    for ly in h.layers:
        assert {tuple(ly[k].shape) for k in ("wqkv", "wo", "wgu", "wd")} <= shapes
    assert tuple(h.wj.shape) in shapes and tuple(h.M.shape) in shapes
    assert all(r[0] <= G.BLOCK and dt == torch.bfloat16 for (r, _, dt) in [(x[0], x[1], x[2]) for x in seen])
