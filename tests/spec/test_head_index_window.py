"""The spec head's indexer buffers are sized for the served ctx (GraphSpec._reserve -> head.reserve at reserve_floor), so its captured draft chain used to score every block of a
c272K k-pool at 1 K live (GLM-5.3 Strix: the c272384 decode cell paid the head's score GEMM / top-n over 68K blocks, ~+1.5 ms per propose, vs 10K at c40960). The head's ensure() now sets
the same `_qcap` bucket the trunk gets (graph_decode.set_index_window), the head's graph keys carry it, and a window the live length outgrew is ignored by the indexer."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends import caps  # noqa: E402
from kyojin_core.graph import kpool_plan  # noqa: E402
from kyojin_core.backends.cuda import graph_decode as GD  # noqa: E402
from kyojin_core.spec.heads import mtp_gqa as QM  # noqa: E402
from kyojin_core.spec.heads.mtp_head import PackMTPHead  # noqa: E402

K, HD, KV_LORA, ROPE = 4, 8, 16, 4


def mla_head():
    m = object.__new__(PackMTPHead)
    m.store = "latent"
    m.kv_lora, m.rope_dim, m.kpool, m.idx_hd = KV_LORA, ROPE, K, HD
    m.state = {"kv": {"spec": {}}, "kpool": {"spec": {}}}
    return m


def qsa_head():
    m = object.__new__(PackMTPHead)
    m.store = "streams"
    m.nkv, m.hd, m.idx_ratio, m.idx_hd, m.hc, m.H = 1, 4, K, HD, 1, 4
    m.state = {"kv": {"spec": {}}, "qsa": {"spec": {}}}
    m._hw = torch.zeros(1, 1, 4)
    m.w = {"hnorm": torch.zeros(4)}
    return m


@pytest.fixture
def accel(monkeypatch):
    monkeypatch.setattr(caps, "on_accel", lambda dev: True)


def test_mla_head_window_follows_the_live_length_not_the_reserved_ctx(accel):
    m = mla_head()
    m.ensure(8 * 1024 * K * 4, "cpu")                              # reserve at the served ctx: 131072 positions -> 32776 pooled blocks
    kp = m.state["kpool"]
    assert kp["pk"].shape[0] == 32776 and kp["_qcap"] == 32776      # window = the whole buffer while the head holds the reserve
    m.ensure(1500, "cpu")                                          # a draft round at 1.5 K live
    assert kp["pk"].shape[0] == 32776                              # the buffer never shrinks
    assert kp["_qcap"] == GD.QSA_WINDOW_BLOCKS                     # the window is the smallest bucket
    m.ensure(40_000, "cpu")                                        # 10002 blocks -> the next power of two
    assert kp["_qcap"] == 16384
    GD.set_index_window(kp, 10 ** 9)                               # never past the buffer
    assert kp["_qcap"] == kp["pk"].shape[0]


def test_qsa_head_window_follows_the_live_length(accel):
    m = qsa_head()
    m.ensure(1 << 20, "cpu")
    qs = m.state["qsa"]
    big = qs["blk_k"].shape[0]
    m.ensure(3000, "cpu")
    assert qs["blk_k"].shape[0] == big and qs["_qcap"] == GD.QSA_WINDOW_BLOCKS


def test_head_graph_keys_carry_the_window():
    a = object.__new__(QM.PackMTPDrafter)
    kp = {"pk": torch.zeros(64, HD), "gt_buf": torch.zeros(K, HD), "_grec": torch.zeros(8, K, HD), "_qcap": 16}
    qs = {"blk_k": torch.zeros(64, HD), "tail_k": torch.zeros(K, HD), "_trec": torch.zeros(8, K, HD), "_qcap": 16}
    a.m = type("M", (), {"state": {"kpool": kp}})()
    k1 = a._state_caps()
    kp["_qcap"] = 32
    assert a._state_caps() != k1                                   # a bucket crossing recaptures the head graphs
    a.m = type("M", (), {"state": {"qsa": qs}})()
    k2 = a._state_caps()
    qs["_qcap"] = 32
    assert a._state_caps() != k2
    b = object.__new__(QM.BatchMTPDraft)
    b.group = [type("M", (), {"state": {"kpool": kp, "qsa": qs}})()]
    k3 = b._caps()
    kp["_qcap"] = 64
    assert b._caps() != k3


def test_windowed_head_scores_equal_the_full_buffer_ones():
    """the indexer reads the first _qcap blocks; with the live blocks inside the window the selection is the one of the whole buffer"""
    from kyojin_core.graph.kpool_plan import window as kpool_window
    g = torch.Generator().manual_seed(3)
    pk = torch.randn(64, HD, generator=g)
    gend = torch.arange(64) * K + (K - 1)
    live = 20                                                       # blocks holding positions
    pk[live:] = 0
    q = torch.randn(1, HD, generator=g)
    st = {"pk": pk, "_gend": gend, "_qcap": 32}
    wk, wg = kpool_window(st, need_p=None, min_rows=4)
    assert wk.shape[0] == 32 and wg.shape[0] == 32
    full = q @ pk.T
    win = q @ wk.T
    mask = gend <= live * K
    assert torch.equal(full[:, :32][:, mask[:32]], win[:, mask[:32]])
    st["_qcap"] = 8                                                 # a window the live length outgrew is ignored outside a capture
    wk2, _ = kpool_window(st, need_p=live, min_rows=4)
    assert wk2.shape[0] == 64
