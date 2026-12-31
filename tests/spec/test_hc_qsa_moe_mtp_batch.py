"""HcQsaMoeMTP under the batched drafter (spec/heads/mtp_gqa.BatchMTPDraft): the head used to ignore `group`, so N sessions' rows were one sequence and `head="last"` gave ONE
logits row; the next chain step then failed with `shape '[1, 4, 2560]' is invalid for input of size 40960` at 4 users. Tiny random head on TorchRef, CPU."""
import math

import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads import mtp_gqa as QM  # noqa: E402
from kyojin_core.spec.heads.mtp_head import PackMTPHead  # noqa: E402

H, HC, NH, NKV, HD, V, E, FF, RK = 16, 2, 2, 1, 8, 40, 4, 12, 6
CFG = {"hidden_size": H, "hc_count": HC, "vocab_size": V, "head_dim": HD, "num_attention_heads": NH, "num_key_value_heads": NKV, "num_experts": E,
       "num_experts_per_tok": 2, "rms_norm_eps": 1e-6, "partial_rotary_factor": 0.5, "rope_theta": 1e4}
D = HC * H


def weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) / math.sqrt(s[-1])  # noqa: E731
    P = "mtp.layers.0."
    t = {"mtp.pre_fc_norm_embed.weight": r(H) * 0.1, "mtp.pre_fc_norm_hidden.weight": r(D) * 0.1, "mtp.fc_embedding.weight": r(H, H), "mtp.fc_hidden.weight": r(H, H),
         "mtp.hc_final.norm.weight": r(D) * 0.1, "mtp.hc_final.down.weight": r(RK, D), "mtp.hc_final.up.weight": r(D, RK), "embed.weight": torch.randn(V, H, generator=g),
         "head.weight": r(V, H) * 3, P + "attn.q.weight": r(2 * NH * HD, H), P + "attn.k.weight": r(NKV * HD, H), P + "attn.v.weight": r(NKV * HD, H),
         P + "attn.o.weight": r(H, NH * HD), P + "attn.q_norm.weight": r(HD) * 0.1, P + "attn.k_norm.weight": r(HD) * 0.1, P + "moe.router.weight": r(E, H),
         P + "moe.experts.gate.weight": r(E, FF, H), P + "moe.experts.up.weight": r(E, FF, H), P + "moe.experts.down.weight": r(E, H, FF)}
    for n in ("attn", "ffn"):
        t.update({P + f"hc.{n}.norm.weight": r(D) * 0.1, P + f"hc.{n}.down.weight": r(RK, D), P + f"hc.{n}.up.weight": r(D, RK), P + f"hc.{n}.inject.weight": r(HC, D)})
    return lambda name: t.get(name)


def head(W):
    return PackMTPHead(TorchRef("cpu"), W, CFG, "hc_qsa_moe")


def session(seed, R):
    g = torch.Generator().manual_seed(50 + seed)
    return torch.randint(0, V, (R,), generator=g), torch.randn(R, D, generator=g)


def test_group_forward_returns_one_logits_row_per_session_equal_to_the_solo_forward():
    W, N, R = weights(), 4, 4
    sess = [session(i, R) for i in range(N)]
    group = [head(W) for _ in range(N)]
    tok = torch.cat([s[0] for s in sess])
    hid = torch.cat([s[1] for s in sess])
    pos = torch.arange(R).repeat(N)
    lg, y = group[0].forward(tok, hid, pos, head="last", group=group)
    assert lg.shape == (N, V) and y.shape == (N * R, D)
    for i, (tk, h) in enumerate(sess):
        lg1, y1 = head(W).forward(tk, h, torch.arange(R), head="last")
        torch.testing.assert_close(lg[i], lg1[0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(y[i * R:(i + 1) * R], y1, rtol=1e-4, atol=1e-4)


def test_each_session_attends_over_its_own_kv_only():
    """two sessions with identical rows but the second one's KV pre-filled with other history must differ; and the first stays equal to its solo run"""
    W, R = weights(), 3
    tk, h = session(1, R)
    other = head(W)
    other.forward(session(9, 5)[0], session(9, 5)[1], torch.arange(5), head="last")          # history in this member's KV
    a, b = head(W), other
    pos = torch.arange(5, 5 + R)
    a_solo = head(W)
    lg_solo, _ = a_solo.forward(tk, h, torch.arange(R), head="last")
    lg, _ = a.forward(torch.cat([tk, tk]), torch.cat([h, h]), torch.cat([torch.arange(R), pos]), head="last", group=[a, b])
    torch.testing.assert_close(lg[0], lg_solo[0], rtol=1e-4, atol=1e-4)
    assert not torch.allclose(lg[0], lg[1], rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("N", [1, 2, 4])
def test_batch_draft_of_n_sessions_equals_n_solo_drafts(N):
    depth, R = 3, 4
    W = weights()
    sess = [session(i, R) for i in range(N)]
    bd = QM.BatchMTPDraft([QM.PackMTPDrafter(head(W), depth=depth, graph=False) for _ in range(N)], graph=False)
    got = bd.run([(tk.tolist(), h, 0) for tk, h in sess])
    assert got.shape == (N, depth)
    for i, (tk, h) in enumerate(sess):
        m = head(W)
        lg, y = m.forward(tk, h, torch.arange(R), head="last")
        t, yl, ref = lg.argmax(-1), y[-1:], []
        ref.append(int(t))
        for s in range(depth - 1):
            lg, yl = m.forward(t, yl, torch.tensor([R + s]), head="last")
            t = lg.argmax(-1)
            ref.append(int(t))
        assert got[i].tolist() == ref, (i, got[i].tolist(), ref)
