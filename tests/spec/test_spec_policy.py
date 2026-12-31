"""spec/policy.py on CPU: the n-gram index equals a full scan (newest earlier occurrence of the 16-token suffix, witness cut), the MTP head's
confidence chain (propose_conf + extend_conf) equals the from-scratch chain, and GraphSpec with the controller on returns the plain greedy ids
(kill flag KYOJIN_SPEC_POLICY=0 = the fixed-depth path). The controller's choices: tests/spec/test_spec_controller.py."""
import random

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.spec.copy_index import CopyIndex  # noqa: E402


def scan(ids, n, k, cmin):
    """full scan: newest j with ids[j-n:j] == suffix (j <= len - 1), continuation ids[j:j+k], cut to the older occurrence's agreement"""
    L = len(ids)
    if L < n + 1:
        return []
    suf = ids[L - n:]
    js = [j for j in range(L - 1, n - 1, -1) if ids[j - n:j] == suf]
    if not js:
        return []
    c = ids[js[0]:js[0] + k]
    if cmin and len(js) > 1:
        a = 0
        while a < len(c) and ids[js[1] + a] == c[a]:
            a += 1
        if a < len(c):
            c = c[:a] if a >= cmin else []
    return c


@pytest.mark.parametrize("seed", range(4))
def test_ngram_index_equals_a_full_scan(seed):
    r = random.Random(seed)
    base = [r.randrange(6) for _ in range(30)]
    ids = base + [r.randrange(6) for _ in range(5)] + base[:25]            # copies and near copies with a small alphabet
    ix = CopyIndex(4, min_match=4)
    ix.reset(ids[:10])
    for t in ids[10:]:
        ix.push([t])
        cur = ix.ids.tolist()
        for k, cmin in ((7, 0), (7, 3), (2, 0)):
            mi = ix.match_info(k, cmin)
            assert (list(mi[0]) if mi else []) == scan(cur, 4, k, cmin)


# ---- the MTP head: confidence chain == the plain chain, probabilities == softmax max
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter
from kyojin_core.spec.heads.mtp_head import PackMTPHead# noqa: E402
from tests.spec.test_mtp_gqa_drafter import CFG, V, brute, hid, weights  # noqa: E402


def test_mtp_conf_chain_equals_the_from_scratch_chain():
    W, depth, ext = weights(4), 3, 2
    dr = PackMTPDrafter(PackMTPHead(TorchRef(), W, CFG), depth=depth, graph=False)
    dr.ext = ext
    seq = [5, 9, 1, 7, 3, 3, 8]
    dr.reset(seq); dr.state.n_ctx = 0
    dr.feed(torch.cat([hid(seq[j], j) for j in range(len(seq))]))
    seq.append(2); dr.push([2])
    d, ps = dr.propose_conf(depth)
    d2, p2 = dr.extend_conf(ext)
    assert d + d2 == brute(W, seq, len(seq) - 2, depth + ext)
    assert len(ps) == depth and len(p2) == ext and all(0 < p <= 1 for p in ps + p2)
    # the next round still drafts the same as a fresh head (the deep tier left no row in the committed KV)
    em = [d[0], 4]
    p0 = len(seq) - 1
    dr.feed(torch.cat([hid(seq[p0] if i == 0 else em[i - 1], p0 + i) for i in range(2)]))
    seq += em; dr.push(em)
    assert dr.propose(depth) == brute(W, seq, len(seq) - 2, depth)


class Ex:
    """toy trunk: next = (prev + tok) % 7 (one-hot logits) and a per-(tok, pos) hidden tap"""
    class be:
        dev = "cpu"

    def __init__(self):
        self.state = {"s": {"spec": {"kind": "kv"}}}

    def run(self, tokens, pos, head_rows="last"):
        st = self.state["s"]
        if "k" not in st:
            st["k"], st["n"] = torch.zeros(4096, dtype=torch.long), 0
        st["k"][pos] = tokens; st["n"] = int(pos[-1]) + 1
        prev = torch.where(pos > 0, st["k"][(pos - 1).clamp(min=0)], torch.zeros_like(pos))
        nxt = (prev + tokens) % 7
        return {"logits": torch.nn.functional.one_hot(nxt, V).float(), "hn": torch.cat([hid(t, p) for t, p in zip(tokens.tolist(), pos.tolist())])}


@pytest.mark.parametrize("env", [{}, {"ng_match": 4, "ng_k": 7, "ng_cmin": 0}, {"ng_match": 0}])
def test_graph_spec_with_the_policy_equals_plain(monkeypatch, env):
    from kyojin_core.spec import graph_spec as gsm
    from kyojin_core.spec import policy as P
    for k, v in env.items():
        monkeypatch.setitem(P.DEFAULTS, k, v)
    monkeypatch.setitem(P.DEFAULTS, "maxd", 5)
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "1")
    dr = PackMTPDrafter(PackMTPHead(TorchRef(), weights(3), CFG), depth=3, graph=False)
    gs = gsm.GraphSpec(Ex(), dr, dr.tap_names, depth=3, graph=False)
    assert gs.depth == 3 and gs.vdepth == 5 and dr.ext == 2
    deep = 0
    for ids in ([1, 2, 3, 4, 5], [3, 1]):
        ref = gsm.PlainDecode(Ex(), graph=False).generate(ids, 40)
        assert gs.generate(ids, 40) == ref
        st = gs.stats()
        assert st["head_rounds"] + st["ng_rounds"] > 0
        deep += st["deep_rounds"]
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", "0")                   # off at call time: the fixed-depth path on the same decoder
    assert gs.generate([1, 2, 3, 4, 5], 40) == gsm.PlainDecode(Ex(), graph=False).generate([1, 2, 3, 4, 5], 40)
    assert "head_rounds" not in gs.stats()
    gs2 = gsm.GraphSpec(Ex(), PackMTPDrafter(PackMTPHead(TorchRef(), weights(3), CFG), depth=3, graph=False), ("hn",), depth=3, graph=False)
    assert gs2.pcap == 0 and gs2.vdepth == 3                         # killed at build: nothing armed past the head depth


@pytest.mark.parametrize("pol", ["1", "0"])
def test_a_cool_down_left_by_the_last_request_does_not_leak(monkeypatch, pol):
    """a request that ends while cooling leaves pend / cool behind: the next request must start clean (it drafted nothing again: stale rows misaligned the head)"""
    from kyojin_core.spec import graph_spec as gsm
    monkeypatch.setenv("KYOJIN_SPEC_POLICY", pol)
    dr = PackMTPDrafter(PackMTPHead(TorchRef(), weights(3), CFG), depth=3, graph=False)
    gs = gsm.GraphSpec(Ex(), dr, dr.tap_names, depth=3, graph=False)
    gs.generate([1, 2, 3, 4, 5], 20)
    gs.cool = 3
    gs.pend.add(dr, torch.zeros(2, CFG["hidden_size"]))
    assert gs.pend.rows
    v0 = gs.vrounds
    assert gs.generate([2, 4, 6], 40) == gsm.PlainDecode(Ex(), graph=False).generate([2, 4, 6], 40)
    assert gs.vrounds > v0
