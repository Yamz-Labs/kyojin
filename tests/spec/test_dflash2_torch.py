"""DFlash2 torch path: fp16-dequantized weights, plain matmul forward, parity with the numpy reference."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec.heads.df2p_head import DFlash2BlockHead
from tests.spec.dflash2_ref import DFlash2DraftHead
from kyojin_core.spec.heads.context_drafter import ContextDrafter
from tests.spec.test_dflash2 import _build_pack


def _taps(seed=5, rows=12, width=320):
    return np.random.default_rng(seed).normal(0, 0.1, size=(rows, width)).astype(np.float32)


@pytest.mark.parametrize("quant", ["q4_0", "q8_0"])
def test_torch_head_loads_pack_to_fp16_and_matches_numpy_logits(tmp_path, quant):
    pack, embed, head = _build_pack(tmp_path / f"tiny_{quant}.pack", quant=quant)
    try:
        # nonzero target head: the forward comparison reads real logits, not a zero row
        target_head = np.random.default_rng(9).normal(0, 0.1, size=head.shape).astype(np.float32)
        ref = DFlash2DraftHead(pack, embed, target_head)
        h = DFlash2BlockHead(pack, embed, target_head, device="cpu", dtype=torch.float16)

        assert h.fc.dtype == torch.float16 and h.sel_hp.dtype == torch.float16 and h.hnorm.dtype == torch.float32
        ly = h.layers[0]
        assert ly.wq.shape == (128, 64) and ly.wq.dtype == torch.float16 and h.fc.shape == (64, 320)   # q / k / v fused

        taps = _taps()
        s_np, s_t = ref.new_state(), h.new_state()
        ref.observe(s_np, taps)
        h.observe(s_t, taps)
        assert s_t.n_ctx == s_np.n_ctx == len(taps)
        assert s_t.k[0].dtype == torch.float16 and s_t.v[0].dtype == torch.float16
        lb_np, r_np = ref.block_logits(s_np, 3, len(taps))
        lb_t, r_t = h.block_logits(s_t, 3, len(taps))
        assert tuple(lb_t.shape) == lb_np.shape and lb_t.dtype == torch.float32
        # Q8_0 weights (int8 * scale) round once to fp16 in the torch head; fp32 numpy does not: slightly wider tolerance.
        tol = 5e-2 if quant == "q8_0" else 2e-2
        np.testing.assert_allclose(lb_t.cpu().numpy(), lb_np, atol=tol, rtol=tol)
        np.testing.assert_allclose(r_t.cpu().float().numpy(), r_np, atol=tol, rtol=tol)
        n_tok, n_prob = ref.draft_conf(s_np, 3, len(taps), ref.max_draft)
        t_out = h.draft_conf(s_t, 3, len(taps), ref.max_draft)
        assert list(t_out[0]) == list(n_tok) and len(t_out[0]) == ref.max_draft
        np.testing.assert_allclose(t_out[1], n_prob, atol=5e-3, rtol=1e-2)
    finally:
        pack.close()


@pytest.mark.parametrize("quant", ["q4_0", "q8_0"])
def test_torch_drafter_greedy_parity_and_protocol(tmp_path, quant):
    pack, embed, head = _build_pack(tmp_path / f"tiny_{quant}.pack", quant=quant)
    try:
        d = ContextDrafter(DFlash2BlockHead(pack, embed, head, device="cpu"))
        assert isinstance(d, ContextDrafter)
        assert d.bound_kind == "dflash2" and d.needs_taps and d.depth == 3
        assert d.tap_names == [f"dflash2.tap{i}" for i in range(1, 6)]
        taps = _taps(seed=7, rows=64)
        ctx = [1, 2, 3, 4, 9]
        d.reset(ctx)
        assert d.propose(3) == []                           # no taps fed yet
        d.feed(taps[:len(ctx) - 1])
        assert d.propose(3) == [0, 0, 0]
        toks, probs = d.propose_conf(2)
        assert toks == [0, 0] and len(probs) == 2 and all(abs(p - 0.25) < 1e-6 for p in probs)
        more, more_p = d.extend_conf(1)
        assert more == [0] and len(more_p) == 1
        d.push([4])
        assert d.propose(2) == []
        d.feed(taps[len(ctx) - 1:len(ctx)], pos0=len(ctx) - 1)
        assert len(d.propose(2)) == 2

        # greedy parity: spec loop (DFlash2 drafts + target verify) == plain greedy.
        prompt = [1, 2, 3]
        target_len = 12
        plain = prompt + [0] * (target_len - len(prompt))
        d.reset(prompt)
        d.feed(taps[:len(prompt) - 1])
        out = list(prompt)
        accepted = drafted = steps = 0
        while len(out) < len(plain):
            remaining = len(plain) - len(out)
            depth = min(d.head.max_draft, max(1, remaining))
            ds = d.propose(depth)
            drafted += len(ds)
            k = 0
            for tok in ds:
                if tok == 0:
                    k += 1
                else:
                    break
            accepted += k
            emitted = (ds[:k] + [0])[:remaining]
            st = d.state
            assert st is not None
            pos0 = int(st.n_ctx)
            d.push(emitted)
            d.feed(taps[pos0:pos0 + len(emitted)], pos0)
            out.extend(emitted)
            steps += 1
        assert out == plain
        assert drafted > 0 and accepted > 0 and steps >= 2
        st = d.state
        assert st is not None and int(st.n_ctx) == len(d.ids) - 1

        # prefix reuse drops rows at/after the cached cut and keeps positions before it
        d.reset([1, 2, 3, 4])
        d.feed(taps[:4])
        assert d.can_reuse_prefix([1, 2, 3, 5], 3)
        assert d.reuse_prefix([1, 2, 3, 5], 3)
        st = d.state
        assert st is not None and int(st.n_ctx) == 3
        assert not bool((st.p[0] >= 3).any())
        d.reset([1, 2])
        st = d.state
        assert st is not None and int(st.n_ctx) == 0
    finally:
        pack.close()
