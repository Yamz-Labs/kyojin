"""ms of one speculative verify pass by row count, warm: the served stepper of a pack (its compiled programs, KV, rewind), the text's own tokens as rows.
A pass whose cost jumps between two row counts is a path that stops there (a trace, a kernel's row bound): --max-rows moves the trace bound to tell them apart.

  <lock> python tools/verify_row_curve.py PACK [--rows 1-17,24,32] [--prompt 2048] [--reps 9] [--max-rows N]
Prints {rows: median ms}, the first (cold) pass of each count, and rows dearer than a wider pass. Every count is warmed before any is timed; the timed passes go round the counts, so
a clock drift moves the whole curve. Checks that the argmax of every wide pass is the one-row decode's (the count of differing rows is printed)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)


def widths(spec: str) -> list:
    out = []
    for p in spec.split(","):
        a, _, b = p.partition("-")
        out += range(int(a), int(b or a) + 1)
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pack")
    ap.add_argument("--rows", default="1-17,24,32")
    ap.add_argument("--prompt", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    os.environ["KYOJIN_KV_DISK_OFF"] = "1"
    import mlx.core as mx
    from transformers import AutoTokenizer

    from kyojin_core.engine import state_kinds  # noqa: F401  (registers the state kinds of the rewind)
    from kyojin_core.server import mlx_meta
    from kyojin_core.server.mlx_engine import MlxEngine
    from kyojin_core.spec.state_iface import snapshot_states
    pack = os.path.expanduser(a.pack)
    meta, Rs = mlx_meta.load_meta(pack), widths(a.rows)
    factory, chunk_of = MlxEngine._stepper_builder(meta.model_type)
    ctx = a.prompt + 4096
    st = factory(meta.path, meta.cfg, ctx, int(chunk_of(ctx)), log=lambda *x, **k: None)()
    if a.max_rows:
        st.max_rows = a.max_rows
    text = open(os.path.join(ROOT, "AGENTS.md"), errors="ignore").read() * 20
    ids = list(AutoTokenizer.from_pretrained(pack).encode(text))
    ids = (ids * (a.prompt // len(ids) + 2))[:a.prompt + max(Rs)]
    lg = st.prefill(ids[:a.prompt])
    mx.eval(lg)
    rows, base = ids[a.prompt:], st.snapshot()

    def argmax(toks):
        am = st.step(toks, rows="all", return_argmax=True)
        return [int(x) for x in (am[0] if st.aux else am)]
    solo = [argmax([t])[0] for t in rows]                             # the one-row decode of the same text
    st.restore(base)

    def one(R):
        t0 = time.perf_counter()
        st.o.flush_lane(st)
        st._mark = (st.ex.state, snapshot_states(st.ex.state, light=True), st.n, rows[:R])      # Stepper.verify_rows, argmax on the device
        am = argmax(rows[:R])
        dt = 1e3 * (time.perf_counter() - t0)
        st.rewind(a.prompt)
        return dt, am
    cold, diff = {}, {}
    for R in Rs:
        cold[R], am = one(R)
        diff[R] = sum(x != y for x, y in zip(am, solo))
        one(R)
    ts = {R: [] for R in Rs}
    for _ in range(a.reps):
        for R in Rs:
            ts[R].append(one(R)[0])
    med = {R: round(sorted(v)[len(v) // 2], 2) for R, v in ts.items()}
    print("warm ms ", med)
    print("cold ms ", {R: round(v, 1) for R, v in cold.items()})
    print("rows whose argmax differs from the one-row decode", {R: d for R, d in diff.items() if d})
    print("dearer than a wider pass", {R: min((v, W) for W, v in med.items() if W > R)[::-1] for R in Rs[:-1] if med[R] > 1.03 * min(v for W, v in med.items() if W > R)})
    if a.json:
        json.dump({"pack": os.path.basename(pack), "prompt": a.prompt, "max_rows": st.max_rows, "warm": med}, open(a.json, "w"))


if __name__ == "__main__":
    main()
