"""The server's own loading path on a tiny pack (load_pack / load_meta -> from_pack -> start -> submit), and the reference that judges its tokens."""
from __future__ import annotations

import contextlib
import io
import os

IDS = [(i * 37 + 5) % 120 for i in range(24)]              # longer than the sliding window of packs._sliding
NEW, CTX = 8, 256


def serve(path: str, device: str) -> list:
    """greedy tokens of one request through the engine `python -m kyojin_core.server --device <device>` builds"""
    log = []
    os.environ.setdefault("KYOJIN_KV_DISK_OFF", "1")            # here, not at import: another module that only reads IDS must keep its disk tier
    with contextlib.redirect_stderr(io.StringIO()):            # the residency line of load_pack: a toy pack is smaller than the interpreter
        if device == "mlx":
            from kyojin_core.server.mlx_engine import MlxEngine
            from kyojin_core.server.mlx_meta import load_meta
            eng = MlxEngine.from_pack(load_meta(path), ctx=CTX, slots=1, log=log.append)
        else:
            from kyojin_core.server.batch_engine import BatchGraphEngine
            from kyojin_core.server.graph_engine import load_pack
            eng = BatchGraphEngine.from_pack(load_pack(path, device), CTX, slots=1, log=log.append)
        eng.start()
    try:
        eng.ready.wait(120)
        if eng.load_error:
            raise RuntimeError(f"load failed: {eng.load_error}\n" + "\n".join(str(x) for x in log)[-3000:])
        h, out = eng.submit(IDS, max_new=NEW), []
        while True:
            ev = h.events.get(timeout=120)
            if ev[0] == "done":
                if ev[1] != "length":
                    raise RuntimeError(f"request ended with {ev[1]!r} after {len(out)} tokens\n" + "\n".join(str(x) for x in log)[-3000:])
                return out
            if ev[0] == "tok":
                out.append(int(ev[1]))
    finally:
        eng.stop()


def reference_logits(path: str, ids: list):
    """[len(ids), vocab] of the torch reference backend on the dense pack"""
    import torch
    from kyojin_core.graph.exec import Executor
    from kyojin_core.server.graph_engine import load_pack
    with contextlib.redirect_stderr(io.StringIO()):
        pk = load_pack(path, "cpu")
    ex = Executor(pk.graph, pk.backend, pk.weights, pk.new_state)
    return ex.run(tokens=torch.tensor(ids), pos=torch.arange(len(ids)), head_rows="all")["logits"].float()


def regret(ref_path: str, toks: list) -> float:
    """how far the served tokens are from the reference's own greedy choice, in standard deviations of its logits, worst step. Read along the served
    text, so two near-equal candidates cost their difference and not a different continuation. A random token costs about 2.5."""
    return gap(reference_logits(ref_path, IDS + toks)[len(IDS) - 1:-1], toks)


def gap(lg, toks: list) -> float:
    """the worst (best logit - logit of the token) / standard deviation over the rows of the reference logits `lg`"""
    return float(((lg.max(-1).values - lg[range(len(toks)), toks]) / lg.std(-1)).max())
