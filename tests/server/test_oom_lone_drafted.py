"""The lone drafted user (engine/lone.resume_session, the commonest one): out of memory in its verify pass or while its KV grows must not end the
reply where the state rewinds; it goes on in plain rounds, with the tokens of the run without a failure."""
import os
import re

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backends.torch_ref import TorchRef, new_state  # noqa: E402
from kyojin_core.engine import graph_decode_ops, lone  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec import state_iface  # noqa: E402
from kyojin_core.spec.graph_spec import GraphSpec  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter, with_taps  # noqa: E402
from kyojin_core.spec.heads.mtp_head import PackMTPHead  # noqa: E402
from tests.graph.test_prefix_snapshot import QCFG  # noqa: E402
from tests.server.test_kv_disk_spec import HCFG, _weights  # noqa: E402
from tests.server.test_lane_head_only import IDS, _env  # noqa: E402,F401
from tests.server import test_lane_head_only as recurrent  # noqa: E402

OOM = "CUDA out of memory. Tried to allocate 34.00 MiB"


def _kv_engine():
    """test_lane_head_only's engine over a trunk of attention layers only (all four with layer 3's matrices): a state that rewinds"""
    W = _weights()

    def weights(n):
        return W(re.sub(r"^layers\.\d\.attn\.", "layers.3.attn.", n))
    pool = SessionPool(with_taps(build({**QCFG, "full_attention_interval": 1}, None)), TorchRef(), weights, new_state, max_ctx=512, max_sessions=3, chunk=16)
    pool.spec_head = (lambda: PackMTPDrafter(PackMTPHead(TorchRef(), weights, HCFG), depth=3, graph=False), ("hn",))
    return BatchGraphEngine(pool, slots=1, ctx=512, log=lambda *a: None)


def _plain():
    os.environ["KYOJIN_SPEC"] = "0"
    eng = _kv_engine()
    eng.start()
    try:
        return recurrent._ask(eng, IDS)[0]
    finally:
        eng.stop()
        os.environ.pop("KYOJIN_SPEC", None)


def _row_counter(monkeypatch):
    """the CPU reference KV appends tensors, where the served ones count rows (static KV): give it the count's rewind, k / v / pos cut to the rows"""
    real = graph_decode_ops.fix_state_n

    def fix(states, n):
        for st in states.values():
            if isinstance(st, dict) and "pos" in st and int(st["k"].shape[0]) > n:
                st.update({key: st[key][:n] for key in ("k", "v", "pos")})
        real(states, n)
    monkeypatch.setattr(graph_decode_ops, "fix_state_n", fix)
    monkeypatch.setattr(state_iface, "pass_rewinds", lambda states, held, rows: True)
    monkeypatch.setattr(BatchGraphEngine, "_rearm_spec", lambda self: None)     # it reads a card's free memory: none here


def _run(monkeypatch, owner, name, call, make=_kv_engine):
    """one lone request; the `call`th use of owner.name does its work, then runs out of memory -> (tokens, last event, engine stats)"""
    real, n = getattr(owner, name), [0]

    def failing(self, *a, **k):
        n[0] += 1
        out = real(self, *a, **k)
        if n[0] == call:
            raise RuntimeError(OOM)
        return out
    monkeypatch.setattr(owner, name, failing)
    eng = make()
    eng.start()
    try:
        h, toks = eng.submit(IDS, max_new=24), []
        while True:
            ev = h.events.get(timeout=120)
            if ev[0] != "tok":
                return toks, ev, dict(eng.stats), n[0]
            toks.append(ev[1])
    finally:
        eng.stop()


@pytest.mark.parametrize("owner, name, call", [(lone.SessionRun, "round", 1), (lone.SessionRun, "round", 3), (GraphSpec, "_prep_decode", 1)])
def test_the_lone_drafted_reply_goes_on_after_out_of_memory(monkeypatch, owner, name, call):
    _row_counter(monkeypatch)
    ref = _plain()
    toks, ev, stats, n = _run(monkeypatch, owner, name, call)
    assert n >= call, "the failure was never reached"
    assert ev[1] == "length", ev
    assert toks == ref and stats.get("oom_lone") == 1


def test_a_lone_recurrent_state_cannot_go_back_so_the_reply_ends_and_says_nothing_wrong(monkeypatch):
    ref = recurrent._plain(IDS)
    toks, ev, stats, n = _run(monkeypatch, lone.SessionRun, "round", 3, make=recurrent._engine)
    assert n >= 3 and ev[1] == "memory" and toks == ref[:len(toks)] and not stats.get("oom_lone")
