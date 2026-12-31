# SPDX-License-Identifier: MIT
"""The served lane path (spec.lane_rounds.lane_drafts) over the mHC DSpark and rnn_hidden heads (torch CPU, no mlx): lanes of different lengths
and anchors over one shared head draft token for token what each drafts alone. Neither head has a batched block pass: the one of m272 drafted
wrong tokens on Metal for all but one lane, which a torch CPU comparison did not show."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads.context_drafter import ContextDrafter  # noqa: E402
from kyojin_core.spec.heads.markov_rnn_head import DsparkRnnHead  # noqa: E402
from kyojin_core.spec.heads.mhc_dspark import MhcDsparkHead  # noqa: E402
from kyojin_core.spec.lane_rounds import lane_drafts  # noqa: E402
from kyojin_core.spec.policy import BatchLength  # noqa: E402

H, V, HC, NH, HD, W_, BLOCK, NE, QA, R = 64, 48, 4, 4, 64, 6, 4, 4, 32, 32
CFG = dict(hidden_size=H, dspark_block_size=BLOCK, dspark_noise_token_id=1, sliding_window=W_, hc_mult=HC, num_attention_heads=NH, head_dim=HD,
           qk_rope_head_dim=16, o_groups=2, vocab_size=V, dspark_n_routed_experts=NE, dspark_num_experts_per_tok=2, dspark_target_layer_ids=[1, 2])


class _W(dict):
    def __call__(self, n):
        return self[n]


def _source(H=H, V=V, taps=2):
    rng = np.random.default_rng(0)
    r = lambda *s: torch.from_numpy((rng.normal(size=s) * 0.2).astype(np.float32))
    n = lambda k: 1 + 0.1 * r(k)
    w = _W({"embed.weight": r(V, H), "head.weight": r(V, H), "mtp.0.main_proj.weight": r(H, taps * H), "mtp.0.main_norm.weight": n(H),
            "mtp.1.norm.weight": n(H), "mtp.1.markov_head.embed.weight": r(V, R), "mtp.1.markov_head.head.weight": r(V, R),
            "mtp.1.confidence_head.proj.weight": r(1, H + R)})
    for s in range(2):
        p = f"mtp.{s}."
        for a in ("attn", "ffn"):
            w.update({p + f"{a}_norm.weight": n(H), p + f"hc.{a}.fn": r(2 * HC + HC * HC, HC * H), p + f"hc.{a}.base": r(2 * HC + HC * HC),
                      p + f"hc.{a}.scale": torch.ones(3)})
        w.update({p + "attn.sinks": r(NH), p + "attn.q_a.weight": r(QA, H), p + "attn.q_a_norm.weight": n(QA), p + "attn.q_b.weight": r(NH * HD, QA),
                  p + "attn.kv.weight": r(HD, H), p + "attn.kv_a_norm.weight": n(HD), p + "attn.o_a.weight": r(R, NH // 2 * HD),
                  p + "attn.o_b.weight": r(H, 2 * R), p + "moe.router.weight": r(NE, H), p + "moe.router.bias": r(NE),
                  p + "moe.experts.gate.weight": r(NE, 32, H), p + "moe.experts.up.weight": r(NE, 32, H), p + "moe.experts.down.weight": r(NE, H, 32),
                  p + "moe.shared.gate.weight": r(32, H), p + "moe.shared.up.weight": r(32, H), p + "moe.shared.down.weight": r(H, 32)})
        m = w[p + "attn.o_a.weight"]
        w[p + "attn.o_a.weight"] = lambda x, m=m: x.to(m.dtype) @ m.T
    return w


class _Lane:
    def __init__(self, dr):
        self.dr, self.s = dr, None


def _drafters(head, n):
    """n drafters over one head, each with its own context length and anchor"""
    out = []
    for i in range(n):
        d = ContextDrafter(head)
        ids = list(range(3, 3 + 5 + (i * 3) % 11))
        d.reset(ids)
        d.feed(torch.randn(len(ids), 2 * H, generator=torch.Generator().manual_seed(i)) * 0.3, 0)
        d.push([2 + i % 7])
        out.append(d)
    return out


def test_torch_heads_declare_no_batched_pass():
    """the mHC head batches only on linears that keep a row's bits (the Mac kernels, tests/mlx/test_mhc_dspark_batch): not on torch"""
    head = MhcDsparkHead("torch", CFG, TorchRef("cpu"), _source(), conf_threshold=0.0)
    assert head.draft_conf_many is None and not head.row_invariant and DsparkRnnHead.draft_conf_many is None


@pytest.mark.parametrize("n", [4, 10])
@pytest.mark.parametrize("threshold", [0.0, 0.5])
def test_lanes_draft_what_each_drafts_alone(n, threshold, monkeypatch):
    head = MhcDsparkHead("torch", CFG, TorchRef("cpu"), _source(), conf_threshold=threshold)
    ds = _drafters(head, n)
    solo = [d.propose(3) for d in ds]
    monkeypatch.setattr("kyojin_core.spec.lane_rounds.tokens_left", lambda s: 1 << 20)
    drafts, fused = lane_drafts([_Lane(d) for d in ds], 3, BatchLength(BLOCK - 1))
    assert not fused and drafts == solo                     # no shared pass, so no row sharing: each lane keeps its own depth
    assert threshold or all(len(t) == 3 for t in drafts)
