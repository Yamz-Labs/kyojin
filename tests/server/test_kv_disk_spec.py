"""Chef's gate for the draft head across a disk restore, on CPU: the qwen3_5 toy trunk (3 GDN + 1 full-attention layer, the 'hn' tap) with a real
PackMTPHead head, served by BatchGraphEngine (one slot) with speculation. A cold request writes its checkpoint; a NEW engine on the same directory (restart) serves
the same prompt from disk. The warm reply must decode WITH speculation (accepted drafts > 0, as the cold one) and give the cold spec text.
Before e3d6e817 the restored session had no head that could continue from the prefix: the warm request decoded without accepted drafts."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from kyojin_core.backends.torch_ref import TorchRef, new_state  # noqa: E402
from kyojin_core.engine import kv_disk as K  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter, with_taps
from kyojin_core.spec.heads.mtp_head import PackMTPHead# noqa: E402
from tests.graph.test_prefix_snapshot import D, QCFG, V, _qweights  # noqa: E402

HCFG = {**QCFG, "attn_output_gate": False, "partial_rotary_factor": 0.5}


def _weights():
    g = torch.Generator().manual_seed(11)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3
    P, NH, NKV, HD = "mtp.layers.0.", 4, 2, 8
    head = {"mtp.fc.weight": r(D, 2 * D), "mtp.pre_fc_norm_embed.weight": 1 + r(D), "mtp.pre_fc_norm_hidden.weight": 1 + r(D), "mtp.norm.weight": 1 + r(D),
            P + "attn_norm.weight": 1 + r(D), P + "ffn_norm.weight": 1 + r(D), P + "attn.q.weight": r(NH * HD, D), P + "attn.k.weight": r(NKV * HD, D),
            P + "attn.v.weight": r(NKV * HD, D), P + "attn.o.weight": r(D, NH * HD), P + "attn.q_norm.weight": 1 + r(HD), P + "attn.k_norm.weight": 1 + r(HD),
            P + "mlp.gate.weight": r(2 * D, D), P + "mlp.up.weight": r(2 * D, D), P + "mlp.down.weight": r(D, 2 * D)}
    trunk = _qweights()
    head["head.weight"] = torch.zeros(V, D)                    # the LM head shared by the trunk and the MTP head: every logit ties, greedy = token 0 for
                                                               # both, so every draft hits (this gate is about the head surviving the restore; the trunk
                                                               # restore is checked bitwise in tests/engine/test_kv_disk.py)
    return lambda n: head[n] if n in head else trunk(n)


def _engine(tmp_path, W):
    pool = SessionPool(with_taps(build(QCFG, None)), TorchRef(), W, new_state, max_ctx=512, max_sessions=1, chunk=16)
    pool.spec_head = (lambda: PackMTPDrafter(PackMTPHead(TorchRef(), W, HCFG), depth=3, graph=False), ("hn",))
    eng = BatchGraphEngine(pool, slots=1, ctx=512, log=lambda *a: None)
    eng.disk = K.KvDisk(str(tmp_path), {"backend": "torch", "model": "qwen-mtp-toy"}, min_tokens=1, writer=False)
    return eng


def _ask(eng, ids, n=24):
    eng.start()
    try:
        h = eng.submit(ids, max_new=n)
        toks = []
        while True:
            ev = h.events.get(timeout=120)
            if ev[0] != "tok":
                break
            toks.append(ev[1])
        assert ev[1] == "length", ev
        return toks, ev[2]
    finally:
        eng.stop()


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_KV_DISK_RO", "KYOJIN_PC_KEEP", "KYOJIN_PC_MIN", "KYOJIN_SPEC"):
        monkeypatch.delenv(k, raising=False)


def test_warm_disk_hit_decodes_with_the_draft_head_and_gives_the_cold_spec_text(tmp_path):
    W = _weights()
    ids = torch.randint(1, V, (300,), generator=torch.Generator().manual_seed(21)).tolist()
    cold, info0 = _ask(_engine(tmp_path, W), ids)
    assert info0["cached_tokens"] == 0 and info0.get("draft_n_accepted", 0) > 0, info0      # the toy head really drafts
    assert list(tmp_path.rglob("*" + K.SUFFIX))
    eng = _engine(tmp_path, W)                                                             # restart: a new engine, a new pool
    warm, info1 = _ask(eng, ids)
    assert info1["cached_tokens"] == 299 and eng.disk.stats.get("drafter_restored") == 1, (info1, eng.disk.stats)
    assert info1.get("draft_n_accepted", 0) > 0, info1
    assert warm == cold


def test_batch_slot_gets_its_drafter_after_a_restart_disk_restore(tmp_path, monkeypatch):
    """BatchGraphEngine (RTX log: 'batched spec: a slot has no drafter (no drafter to reuse or clone for the cached prefix)'): after a restart,
    prefix_deeper -> pool_restore puts the head in sess['dr'] BEFORE _init_slot_dr, which then reuses it as a kept drafter. Batched spec needs a
    capture-safe CUDA backend, so its probes are stubbed here (capture safety, VRAM fit, graph reserve); the drafter logic is the real one."""
    import types
    import kyojin_core.backends.cuda.graph_decode as gd
    import kyojin_core.spec.batch_spec as bs
    from kyojin_core.server.batch_engine import BatchGraphEngine, _Slot
    W = _weights()
    ids = torch.randint(1, V, (300,), generator=torch.Generator().manual_seed(21)).tolist()
    _ask(_engine(tmp_path, W), ids)                                                         # cold: writes the checkpoint with the head
    pool = SessionPool(with_taps(build(QCFG, None)), TorchRef(), W, new_state, max_ctx=512, max_sessions=3, chunk=16)
    pool.spec_head = (lambda: PackMTPDrafter(PackMTPHead(TorchRef(), W, HCFG), depth=3, graph=False), ("hn",))
    eng = BatchGraphEngine(pool, ctx=512, slots=2, log=lambda *a: None)
    eng.disk = K.KvDisk(str(tmp_path), {"backend": "torch", "model": "qwen-mtp-toy"}, min_tokens=1, writer=False)
    monkeypatch.setattr(pool, "_batch_spec_ok", lambda: True)
    monkeypatch.setattr(bs, "spec_fits_delta", lambda *a, **k: True)
    monkeypatch.setattr(gd, "reserve", lambda *a, **k: None)
    hit = eng.prefix_deeper(None, ids, None, lone=False)
    assert hit is not None and hit[1] == 299, hit
    s = types.SimpleNamespace(ids=ids, max_new=8, n_gen=0)
    sl = _Slot(hit[0], s, None)
    eng._init_slot_dr(sl, cached=hit[1])
    assert eng.stats["batch_spec_no_drafter"] == 0 and sl.dr is not None
    assert sl.dr.mv == 298 and sl.dr.ids == ids                     # reuse_prefix: head KV up to the mark, the prompt tail queued for the head
