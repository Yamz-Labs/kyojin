"""The sweep's CPU toy server: the real V2 HTTP stack (kyojin_core.server App + make_server: routes, /health, /metrics, sampling defaults)
over the tests' fake engine (byte tokens, a fixed reply; replies report draft counters unless KYOJIN_SPEC=0, like a served spec decode). Started by the 'toy-cpu' cell of tools/sweep_cells.yaml from the repo root:
    python tests/tools/fixtures/toy_server.py --port 8499 --ctx 4096
SIGTERM stops it cleanly."""
import argparse
import json
import os
import signal
import sys
import threading

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from kyojin_core.server import App, make_server                       # noqa: E402
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily         # noqa: E402


NO_DRAFTS = IGNORE_SPEC_FLAG = False


class ToyEngine(FakeEngine):
    """FakeEngine whose replies report draft counters, as a served spec decode does, unless the server runs with KYOJIN_SPEC=0 (the plain twin)"""

    def _run(self, h, n_prompt, limit):
        put = h.events.put

        def tagged(ev):
            if ev[0] == "done" and (os.environ.get("KYOJIN_SPEC", "1") != "0" or IGNORE_SPEC_FLAG) and not NO_DRAFTS and ev[2]["completion_tokens"] > 1:
                n = ev[2]["completion_tokens"]
                ev = (ev[0], ev[1], {**ev[2], "spec_rounds": max(1, n // 3), "draft_n": 3 * max(1, n // 3), "draft_n_accepted": n - max(1, n // 3)})
            put(ev)
        h.events.put = tagged
        super()._run(h, n_prompt, limit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--reply", default="The quick brown fox jumps over the lazy dog. " * 4)
    ap.add_argument("--delay", type=float, default=0.002, help="seconds per token (a decode the bench can time)")
    ap.add_argument("--fail-when-plain", action="store_true", help="exit 3 when started with KYOJIN_SPEC=0 (a plain twin that cannot start)")
    ap.add_argument("--device", default="cpu", help="ignored (a serve line's device, for the sweep's vision gate)")
    ap.add_argument("--no-drafts", action="store_true", help="a pack without a drafter: replies never report drafts")
    ap.add_argument("--ignore-spec-flag", action="store_true", help="keeps drafting under KYOJIN_SPEC=0 (an engine that ignores the kill flag)")
    a = ap.parse_args()
    if os.environ.get("TOY_ENV_DUMP"):                                 # the sweep tests read what the served process really got
        open(os.environ["TOY_ENV_DUMP"], "a").write(json.dumps({k: os.environ.get(k) for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_SPEC")}) + "\n")
    ap_ignore = a.ignore_spec_flag
    global NO_DRAFTS, IGNORE_SPEC_FLAG
    NO_DRAFTS, IGNORE_SPEC_FLAG = a.no_drafts, ap_ignore
    a.reply = os.environ.get("TOY_REPLY") or a.reply                   # the cell's env reaches the server (sweep env expansion test)
    if a.fail_when_plain and os.environ.get("KYOJIN_SPEC") == "0":
        print("toy server: refusing to start without speculation", flush=True)
        sys.exit(3)
    eng = ToyEngine(ctx=a.ctx, reply=a.reply, slots=4, delay=a.delay)
    st = eng.status
    eng.status = lambda: {**st(), "engine": "toy", "engine_sha": "toy", "engine_backend": "cpu-fake"}   # an identity: the bench's cells are valid
    app = App(eng, ByteTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids={0})
    srv = make_server(app, "127.0.0.1", a.port)
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=srv.shutdown, daemon=True).start())
    print(f"toy server on 127.0.0.1:{a.port} ctx {a.ctx}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
