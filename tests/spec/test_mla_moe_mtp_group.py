"""MlaMoeMTP under the batched drafter (spec/heads/mtp_gqa.BatchMTPDraft): the head used to ignore `group`, so N sessions' rows ran the attention / indexer on ONE session's state and
`head="last"` gave ONE logits row; the next chain step then failed at 4 users with `Sizes of tensors must match except in dimension 1. Expected size 1 but got size 4`
(GLM-5.3 --slots 4 -> HTTP 500). Stub backend on CPU: checks per-session state, per-session position slice and one logits row per session."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.spec.heads.mtp_head import PackMTPHead  # noqa: E402

D, V, N, R = 8, 20, 4, 3


class StubBe:
    dev = "cpu"

    def __init__(self):
        self.mla, self.idx, self.only = [], [], []

    def embed(self, tok, norm_eps=0.0, table=None):
        return table[tok]

    def rmsnorm(self, x, eps=0.0, weight=None, split=None):
        return x

    def linear(self, x, weight=None):
        return x @ weight.T

    def kpool_indexer(self, cur, qa, state=None, **kw):
        self.idx.append((state["id"], cur.shape[0], self._cur_pos.tolist()))
        return None

    def attn_mla(self, q, kva, pos, allow, state=None, **kw):
        self.mla.append((state["id"], q.shape[0], pos.tolist()))
        self.only.append(getattr(self, "state_only", False))
        return q

    def add(self, a, b):
        return a + b

    def moe_route(self, x, **kw):
        return None, None

    def moe_experts(self, x, sel, rw, **kw):
        return torch.zeros_like(x)

    def lm_head(self, y, vocab=0, softcap=0.0, weight=None):
        return y @ weight.T


def head(be, ident):
    g = torch.Generator().manual_seed(1)
    eye, L = torch.eye(D), "layers.1."
    w = {L + f"attn.{n}.weight": eye for n in ("q_a", "q_b", "kv_a", "kv_b", "o", "indexer.k", "indexer.q_b", "indexer.proj", "indexer.k_norm", "indexer.compressor.gate")}
    w[L + "attn.indexer.compressor.ape"] = eye
    w.update({"embed.weight": torch.randn(V, D, generator=g), L + "mtp.eh_proj.weight": torch.randn(D, 2 * D, generator=g), "head.weight": torch.randn(V, D, generator=g)})
    w.update({L + n: eye for n in ("mtp.enorm.weight", "mtp.hnorm.weight", "mtp.shared_head_norm.weight", "attn_norm.weight", "ffn_norm.weight",
                                   "attn.q_a_norm.weight", "attn.kv_a_norm.weight", "moe.router.weight", "moe.experts.gate.weight",
                                   "moe.experts.up.weight", "moe.experts.down.weight")})
    cfg = dict(num_hidden_layers=1, hidden_size=D, vocab_size=V, num_attention_heads=1, rms_norm_eps=1e-6, kv_lora_rank=1, index_n_heads=1,
               index_head_dim=1, num_experts_per_tok=1, n_routed_experts=1)
    m = PackMTPHead(be, w.get, cfg, "mla_moe")
    m.state = {"kv": {"id": ident}, "kpool": {"id": ident}}
    return m


def test_group_forward_runs_each_session_on_its_own_state_and_returns_one_row_each():
    be = StubBe()
    group = [head(be, i) for i in range(N)]
    tok = torch.randint(0, V, (N * R,))
    hid = torch.randn(N * R, D)
    pos = torch.arange(N * R) + 100
    lg, y = group[0].forward(tok, hid, pos, head="last", group=group)
    assert lg.shape == (N, V) and y.shape == (N * R, D)
    assert [m[0] for m in be.mla] == list(range(N)) and [m[0] for m in be.idx] == list(range(N))
    assert all(m[1] == R for m in be.mla)
    assert [m[2] for m in be.mla] == [list(range(100 + i * R, 100 + (i + 1) * R)) for i in range(N)]
    assert [m[2] for m in be.idx] == [m[2] for m in be.mla]


def test_solo_forward_unchanged_one_row():
    be = StubBe()
    m = head(be, 0)
    lg, y = m.forward(torch.randint(0, V, (R,)), torch.randn(R, D), torch.arange(R), head="last")
    assert lg.shape == (1, V) and len(be.mla) == 1 and be.mla[0][1] == R


def test_a_fill_stops_at_the_last_state_write():
    be, ran = StubBe(), []
    be.moe_route = lambda x, **kw: ran.append("moe") or (None, None)
    m = head(be, 0)
    tok, hid = torch.randint(0, V, (R,)), torch.randn(R, D)
    assert m.forward(tok, hid, torch.arange(R), head=None) == (None, None)
    assert len(be.idx) == 1 and be.mla == [(0, R, [0, 1, 2])] and not ran     # both states written, the layer behind them not run
    m.forward(tok, hid, torch.arange(R, 2 * R), head="last")
    assert ran == ["moe"] and be.only == [True, False]                       # attention was told on the fill only


def test_batch_mtp_draft_caps_tracks_mla_k_and_kpool_pk():
    from kyojin_core.spec.heads.mtp_gqa import BatchMTPDraft
    b = object.__new__(BatchMTPDraft)
    m0 = type("M", (), {"state": {"kv": {"k": torch.zeros(2048, 8), "n": 0}, "kpool": {"pk": torch.zeros(520, 4), "gt_buf": torch.zeros(4, 4)}}})()
    b.group = [m0]
    c1 = b._caps()
    assert c1[0][:2] == (("k", 2048), ("pk", 520, 0, 0))
    m0.state["kv"]["k"] = torch.zeros(4096, 8)
    c2 = b._caps()
    assert c2 != c1 and c2[0][:2] == (("k", 4096), ("pk", 520, 0, 0))
