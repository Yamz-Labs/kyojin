"""spec/heads/paired_mtp.MtpDrafter: the graph MTP layer (Hy4 nextn & co) resumes a prefix from its kept taps, bit-exactly.
A toy layer replaces the MTP graph (its output depends on every committed KV row, held in a real static_kv state), so a resumed
head is checked against a fresh drafter that read the whole prompt. CPU only."""
import pytest

from types import SimpleNamespace

pytest.importorskip("torch")
import torch

from kyojin_core.spec.heads import paired_mtp as GM
from kyojin_core.spec.heads.mtp_head import MTPHead

V, CAP = 50, 96


class Toy(GM.MtpDrafter):
    def __init__(self, depth=3):                                       # no graph build: the layer is run() below, on the drafter itself
        self.depth, self.dev, self.D, self.vocab = depth, "cpu", 1, V
        self.ex = SimpleNamespace(state={"kv": {"kk": torch.zeros(1, CAP, 1), "vv": torch.zeros(1, CAP, 1), "n": 0}})
        self.state = SimpleNamespace(n_ctx=0)
        self.ids, self.pend, self.mv = [], [], 0
        self.stats = {"calls": 0, "drafted": 0, "rows": 0, "graph_calls": 0}
        self._g, self.ext = {}, 0
        self._hk, self._nt = [], 0
        self.ex.run = self.run
        self.head = head = object.__new__(MTPHead)                         # the real head calls, over the toy run
        head.OPS, head.out, head.be = "torch", "y", None
        head.project = lambda t, h: torch.cat([t[:, None].to(h.dtype), h], 1)
        head.logits = lambda y: torch.nn.functional.one_hot(y.reshape(-1).long() % V, V)

    def _graph_ok(self):
        return False

    def run(self, x, pos, _fill=False):
        t, h, st, ys = x[:, 0].long(), x[:, 1:], self.ex.state["kv"], []
        for i in range(int(t.shape[0])):
            p = int(pos[i])
            st["kk"][0, p, 0] = float(int(t[i]))
            st["vv"][0, p, 0] = float(h[i].reshape(-1)[0])
            st["n"] = p + 1
            ys.append((st["kk"][0, :p + 1, 0] * torch.arange(1, p + 2)).sum() * 7 + st["vv"][0, :p + 1, 0].sum() * 3)
        return {"y": torch.stack(ys).reshape(-1, 1)}


def taps(ids, a, b):
    return torch.tensor([[float((p * 5 + ids[p]) % 13)] for p in range(a, b)])


def read_prompt(dr, ids, start=0, chunk=16):
    """BatchGraphEngine's prefill: prefill_chunk for every piece but the last, state.n_ctx + feed for the last"""
    for a in range(start, len(ids), chunk):
        b = min(len(ids), a + chunk)
        if b < len(ids):
            dr.prefill_chunk(taps(ids, a, b), a)
        else:
            dr.state.n_ctx = a
            dr.feed(taps(ids, a, b))


A = [(i * 7 + 3) % V for i in range(20)]


def ref_drafts(ids, first):
    d = Toy()
    d.reset(ids)
    read_prompt(d, ids)
    d.push([first])
    return d.propose(3)


def turn1(first=11):
    d = Toy()
    d.reset(A)
    read_prompt(d, A)
    d.push([first])
    out = d.propose(3)
    assert len(out) == 3
    seq = A + [first]                                                 # one verified round: 2 rows kept
    d.feed(taps(seq + [out[0]], len(A), len(A) + 2))
    d.push([out[0], 9])
    d.propose(3)
    return d


@pytest.mark.parametrize("cached", [19, 17, 12, 21, 22])
def test_soft_resume_below_or_past_the_commit_is_bit_exact(cached):
    """an earlier turn cut / generated tokens that matched: rewind or recommit from the kept taps"""
    d = turn1()
    seq = d.ids
    B = seq[:cached] + [41, 42, 43]
    assert d.mv != cached
    assert d.reuse_refusal(B, cached) is None and d.can_reuse_prefix(B, cached)
    assert d.reuse_prefix(B, cached) and d.mv == cached and d.ex.state["kv"]["n"] == cached
    read_prompt(d, B, start=cached)
    d.push([5])
    assert d.propose(3) == ref_drafts(B, 5)


def test_soft_resume_refusals_say_why():
    d = turn1()
    B = d.ids[:12] + [41, 42]
    assert d.reuse_refusal([1] + B[1:], 12) and "differ" in d.reuse_refusal([1] + B[1:], 12)
    d._taps = [(q0, G) for q0, G in d._taps if q0 >= 18]                    # taps below row 18 aged out
    assert "kept taps" in d.reuse_refusal(B, 12) and not d.can_reuse_prefix(B, 12)
    assert not d.reuse_prefix(B, 12)


@pytest.mark.parametrize("cached", [19, 12, 21])
def test_single_slot_drafter_resumes_from_kept_taps(cached):
    d = Toy()
    d.reset(A)
    read_prompt(d, A)
    d.push([11])
    out = d.propose(3)
    seq = A + [11]
    d.feed(taps(seq + [out[0]], len(A), len(A) + 2))
    d.push([out[0], 9])
    d.propose(3)
    B = d.ids[:cached] + [41, 42, 43]
    assert d.can_reuse_prefix(B, cached) and d.reuse_prefix(B, cached) and d.mv == cached
    read_prompt(d, B, start=cached)
    d.push([5])
    assert d.propose(3) == ref_drafts(B, 5)
