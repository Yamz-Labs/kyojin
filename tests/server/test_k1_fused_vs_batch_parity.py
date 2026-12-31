"""K=1 parity: a lone decoding lane runs the session's fused GraphSpec rounds (engine/lone.resume_session -> GraphSpec.resume); the generic batched path
(_step_batch_spec with len(dec) == 1) must emit the exact same greedy tokens. V2 documents the fused path as the one K=1 exception to the
batched rounds, so it is only honest while both equal plain greedy decode (CPU toy trunk + the real PackMTPHead head, no server)."""
import os
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from kyojin_core.graph.flat_rows import layout
from kyojin_core.backends.torch_ref import TorchRef, new_state  # noqa: E402
from kyojin_core.engine import lone  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
import kyojin_core.backends.cuda.graph_decode as gd_mod  # noqa: E402
import kyojin_core.spec.batch_spec as bs_mod  # noqa: E402
from kyojin_core.spec.state_iface import verify_pass  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter, with_taps
from kyojin_core.spec.heads.mtp_head import PackMTPHead# noqa: E402
from tests.graph.test_prefix_snapshot import QCFG, V  # noqa: E402
from tests.server.test_kv_disk_spec import HCFG, _weights  # noqa: E402

IDS = torch.randint(1, V, (120,), generator=torch.Generator().manual_seed(7)).tolist()
N_NEW = 24


def _engine(head=True):
    W = _weights()
    g = with_taps(build(QCFG, None)) if head else build(QCFG, None)
    pool = SessionPool(g, TorchRef(), W, new_state, max_ctx=512, max_sessions=3, chunk=16)
    if head:
        pool.spec_head = (lambda: PackMTPDrafter(PackMTPHead(TorchRef(), W, HCFG), depth=3, graph=False), ("hn",))
    return BatchGraphEngine(pool, slots=1, ctx=512, log=lambda *a: None)


class CpuBatchVerify:
    """CPU stand-in of the CUDA BatchGraphDecode: the same contract (run(tokens, p0s) -> [N * rows, vocab] logits, outputs() -> the tap rows), each
    session's rows fed eagerly to its own toy executor (a verify pass for rows > 1, so rewind_states sees what it sees on the device)."""
    def __init__(self, execs, rows=1, wrap=None, warmups=1, total=None):
        self.execs, self.rows, self.total = execs, rows, total
        self.n_capture = self.n_eager = self.n_replay = 0
        self._o = {}

    def run(self, tokens, p0s, ks=None):
        N, M = len(self.execs), self.rows
        toks = torch.as_tensor(tokens, dtype=torch.long).reshape(N, M)
        pick = slice(None)
        if ks is not None:                                       # `total` flat rows: each session's own, the spare ones behind
            gi, fi, _ = layout(ks, M, self.total)
            pick = torch.tensor(fi)
            toks = toks.reshape(-1)[pick][torch.tensor(gi)].reshape(N, M)
        outs = []
        for i, ex in enumerate(self.execs):
            pos = torch.arange(int(p0s[i]), int(p0s[i]) + M)
            if M > 1:
                with verify_pass():
                    outs.append(ex.run(tokens=toks[i], pos=pos, head_rows="all"))
            else:
                outs.append(ex.run(tokens=toks[i], pos=pos, head_rows="all"))
        self._o = {k: torch.cat([o[k].reshape(M, -1) for o in outs])[pick] for k in outs[0] if k != "logits"}
        return torch.cat([o["logits"].reshape(M, -1) for o in outs])[pick]

    def outputs(self):
        return self._o


def _run(eng):
    eng.start()
    try:
        h = eng.submit(IDS, max_new=N_NEW)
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
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_PC_KEEP", "KYOJIN_PC_MIN", "KYOJIN_SPEC"):
        monkeypatch.delenv(k, raising=False)


def test_k1_fused_and_batched_paths_emit_the_same_greedy_tokens(monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC", "0")
    plain, _ = _run(_engine())                                       # reference: speculation off, plain greedy
    monkeypatch.delenv("KYOJIN_SPEC")

    fused_eng = _engine()
    fused, info = _run(fused_eng)                                    # fused: engine/lone.resume_session resumes GraphSpec
    assert fused_eng.stats.get("lone_gs_runs", 0) >= 1, fused_eng.stats
    assert info.get("draft_n_accepted", 0) > 0, info                 # the head really drafted (a non-trivial K=1 spec round)

    batch_eng = _engine()
    monkeypatch.setattr(lone, "resume_session", lambda eng, dec: False)          # the lone lane stays on the generic batched path
    monkeypatch.setattr(batch_eng.pool, "_batch_spec_ok", lambda: True)          # batched spec is CPU-off by default: run it on the toy
    monkeypatch.setattr(gd_mod, "BatchGraphDecode", CpuBatchVerify)              # the verify graphs are CUDA-only: eager per-session passes
    monkeypatch.setattr(bs_mod, "spec_fits_delta", lambda *a, **kw: True)        # VRAM fit check of the armed sessions: not a CPU question
    batched, _ = _run(batch_eng)
    assert batch_eng.stats.get("lone_gs_runs", 0) == 0
    assert batch_eng.stats.get("batch_spec_rounds", 0) >= 1 and batch_eng.stats.get("batch_spec_accepted", 0) > 0, batch_eng.stats   # real K=1 verify rounds

    assert len(plain) == N_NEW
    assert fused == plain
    assert batched == plain
    assert fused == batched
