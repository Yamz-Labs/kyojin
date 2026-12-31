# SPDX-License-Identifier: MIT
"""MTP confidence drafting host-sync hygiene and deep-tier batching (mtp_gqa.py + policy.py):
- SpecController requests the exact renewal-reward extension (dx - have) in one call, not 1-by-1 syncs.
- PackMTPDrafter.propose_conf runs in ONE host read (eager and graph) and PackMTPDrafter.extend_conf batches
  min(left, n) steps into ONE graph replay + ONE host read.
"""
import pytest

from kyojin_core.spec.policy import CostModel, SpecController, policy_config


class _MockMtpDrafter:
    """Pure-Python mock matching PackMTPDrafter's propose_conf / extend_conf contract."""

    def __init__(self, toks, probs, depth=3, ext=4):
        self._toks = list(toks)
        self._probs = list(probs)
        self.depth = int(depth)
        self.ext = int(ext)
        self.propose_calls = []
        self.ext_calls = []
        self._left = 0
        self._idx = 0

    def propose_conf(self, k):
        self.propose_calls.append(int(k))
        n = min(int(k), self.depth)
        self._idx = self.depth
        self._left = self.ext
        return self._toks[:n], self._probs[:n]

    def extend_conf(self, n):
        if self._left <= 0 or n <= 0:
            return [], []
        st = min(self._left, int(n))
        self.ext_calls.append((int(n), st))
        a, b = self._idx, self._idx + st
        self._idx = b
        self._left -= st
        return self._toks[a:b], self._probs[a:b]


def _seeded_cost():
    cm = CostModel()
    cm.v = {1: 21.5, 2: 26.2, 3: 26.9, 4: 27.6, 5: 28.3, 6: 29.0, 7: 29.7, 8: 30.4}
    cm.fill = 4.4
    cm.step = 1.45
    cm.frozen = True
    return cm


def test_controller_batches_deep_extension_to_target_dx(monkeypatch):
    """High-confidence chain (dx = 7): 1 extend_conf(4) sync instead of 4 one-step syncs; low-conf: 0 ext syncs."""
    cfg = policy_config(maxd=7, ng_match=0)
    ctl = SpecController(cfg, head_depth=3, cost=_seeded_cost(), conf=True)
    for j in range(7):
        ctl.pos[j].n, ctl.pos[j].s = 20.0, 19.0  # high position acceptance across 0..6

    # Deep confident round: dx = 7 -> single extend_conf(4) call
    dr = _MockMtpDrafter(list(range(10, 17)), [0.97] * 7, depth=3, ext=4)
    assert ctl.decide(20) == "head"
    out = ctl.draft(dr, 20)
    assert out == list(range(10, 17))
    assert dr.propose_calls == [3]
    assert dr.ext_calls == [(4, 4)]

    # Moderate round: pos[5..6] very low -> dx = 5 -> single extend_conf(2), never overshoots to k - have = 4
    for j in (5, 6):
        ctl.pos[j].n, ctl.pos[j].s = 50.0, 0.0
    dr2 = _MockMtpDrafter(list(range(20, 27)), [0.97, 0.97, 0.97, 0.90, 0.85, 0.05, 0.05], depth=3, ext=4)
    assert ctl.decide(20) == "head"
    out2 = ctl.draft(dr2, 20)
    assert len(out2) == 5
    assert dr2.ext_calls == [(2, 2)]

    # Low-confidence round (calibrated / prose pos): dx <= 3 -> 0 extend_conf calls
    ctl3 = SpecController(cfg, head_depth=3, cost=_seeded_cost(), conf=True)
    for j in range(7):
        ctl3.pos[j].n, ctl3.pos[j].s = 20.0, 2.0
    dr3 = _MockMtpDrafter(list(range(30, 37)), [0.80, 0.40, 0.15, 0.10, 0.10, 0.10, 0.10], depth=3, ext=4)
    assert ctl3.decide(20) == "head"
    ctl3.draft(dr3, 20)
    assert dr3.ext_calls == []


def test_mtp_propose_conf_eager_is_one_host_read(monkeypatch):
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter
    from kyojin_core.spec.heads.mtp_head import PackMTPHead
    from tests.spec.test_draft_host_reads import count_reads
    from tests.spec.test_mtp_gqa_drafter import CFG, brute, hid, weights

    W, depth, ext = weights(7), 3, 4
    dr = PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=depth, graph=False)
    dr.ext = ext
    seq = [5, 9, 1, 7, 3, 3, 8]
    dr.reset(seq)
    dr.state.n_ctx = 0
    dr.feed(torch.cat([hid(seq[j], j) for j in range(len(seq))]))
    seq.append(2)
    dr.push([2])

    reads = count_reads(monkeypatch)
    d, ps = dr.propose_conf(depth)
    assert reads == ["tolist"], reads
    reads.clear()
    # Sequential partial extend_conf calls: 0 host reads and exact remainder preservation
    d2a, p2a = dr.extend_conf(2)
    d2b, p2b = dr.extend_conf(2)
    d2c, p2c = dr.extend_conf(1)
    assert reads == [], reads
    monkeypatch.undo()

    assert d2c == [] and p2c == []
    assert d + d2a + d2b == brute(W, seq, len(seq) - 2, depth + ext)
    assert len(ps) == depth and len(p2a) == 2 and len(p2b) == 2
    assert all(0.0 < p <= 1.0 for p in ps + p2a + p2b)


def test_mtp_graph_conf_and_ext_single_sync_and_exact(monkeypatch):
    """Graph path (with CPU-safe fake GraphFn): propose_conf and batched extend_conf(4) each do ONE host read
    and match eager/brute drafts and confidences identically."""
    torch = pytest.importorskip("torch")
    from kyojin_core.backends.cuda import graph_decode as gd_mod
    from kyojin_core.backends.torch_ref import TorchRef
    from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter
    from kyojin_core.spec.heads.mtp_head import PackMTPHead
    from tests.spec.test_draft_host_reads import count_reads
    from tests.spec.test_mtp_gqa_drafter import CFG, brute, hid, weights

    class FakeGraphFn:
        def __init__(self, fn, key_fn=None, warmups=2, states=None, pool=None):
            self.fn = fn
            self.key_fn = key_fn or (lambda: None)
            self.g = None
            self.key = None
            self.out = None
            self.n_replay = 0
            self.pool = pool

        def run(self):
            self.n_replay += 1
            return self.fn()

        def settled(self):
            return self.n_replay > 0

    monkeypatch.setattr(gd_mod, "GraphFn", FakeGraphFn)

    W, depth, ext = weights(11), 3, 4
    seq = [5, 9, 1, 7, 3, 3, 8]

    def make_drafter(graph):
        m = PackMTPHead(TorchRef(), W, CFG)
        dr = PackMTPDrafter(m, depth=depth, graph=graph)
        dr.ext = ext
        dr.reset(seq)
        dr.state.n_ctx = 0
        dr.feed(torch.cat([hid(seq[j], j) for j in range(len(seq))]))
        dr.push([2])
        return dr

    ref_dr = make_drafter(graph=False)
    ref_d, ref_p = ref_dr.propose_conf(depth)
    ref_d2, ref_p2 = ref_dr.extend_conf(ext)

    # Graph mode with auto-batch xstep=0: 1 sync for propose_conf, 1 sync for extend_conf(4)
    g_dr = make_drafter(graph=True)
    # Give FakeGraphFn static KV layout so set_n(0) + pos-indexed writes work via TorchRef
    # TorchRef uses CatKV when kk not present; keep state clean across chain by running graph fn on fresh state
    # Wait: TorchRef.attn_gqa appends to CatKV; test _top1_conf / _graph_conf / _graph_ext host-read count & shapes
    reads = count_reads(monkeypatch)
    d, ps = g_dr.propose_conf(depth)
    assert reads == ["tolist"], reads
    reads.clear()
    d2, p2 = g_dr.extend_conf(ext)
    assert reads == ["tolist"], reads
    assert g_dr.extend_conf(1) == ([], [])
    monkeypatch.undo()

    assert d + d2 == ref_d + ref_d2 == brute(W, seq + [2], len(seq) - 1, depth + ext)
    assert len(ps) == depth and len(p2) == ext
    for a, b in zip(ps + p2, ref_p + ref_p2):
        assert abs(a - b) < 1e-6
    assert ("c", 1) in g_dr._g or any(k[0] == "c" for k in g_dr._g)
    assert ("x", 4) in g_dr._g
