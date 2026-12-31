# SPDX-License-Identifier: MIT
"""Graceful stop of a served engine, the same for every engine and device (torch BatchGraphEngine, MlxEngine).

SIGTERM (launchd, systemd, docker stop, kill) and SIGINT (Ctrl-C, kill -INT, also when the launcher started the server with SIGINT ignored)
both end serve_forever with KeyboardInterrupt, then:
  1. no new request is admitted: the listener stops accepting, and a request that still arrives on an open keep-alive connection gets a 503
  2. the replies in flight finish, up to GRACE_S seconds (10; a second signal ends the wait at once)
  3. engine.stop(): the serving thread ends, and the disk KV tier writes every queued checkpoint (fsync of the file and of its directory)
  4. the listener closes, the process exits 0
Without it the default SIGTERM killed the process with the checkpoint of the last reply still queued in memory (written after the reply)."""
from __future__ import annotations

import signal
import threading
import time


def install_signals() -> None:
    """SIGTERM behaves as Ctrl-C; SIGINT is restored when the launcher left it ignored (`cmd &` without job control). Main thread only."""
    if threading.current_thread() is not threading.main_thread():
        return
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if signal.getsignal(signal.SIGINT) is signal.SIG_IGN:
        signal.signal(signal.SIGINT, signal.default_int_handler)


GRACE_S = 10.0


def in_flight(app) -> int:
    return len(app.metrics.running)


def graceful_stop(srv, app, eng, log=print) -> None:
    """steps 1-4 above (serve_forever has returned)"""
    t0 = time.time()
    app.draining = True
    try:
        n = in_flight(app)
        if n:
            log(f"[kyojin] stopping: {n} reply(ies) in flight, waiting up to {GRACE_S:.0f}s")
            end = t0 + GRACE_S
            while in_flight(app) and time.time() < end:
                time.sleep(0.05)
            if in_flight(app):
                log(f"[kyojin] stopping: {in_flight(app)} reply(ies) still running after the grace; they end now")
    except KeyboardInterrupt:
        log("[kyojin] second stop signal: no more waiting for the replies in flight")
    old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)} if threading.current_thread() is threading.main_thread() else {}
    for s in old:
        signal.signal(s, signal.SIG_IGN)                               # the checkpoint flush below is bounded (kv_disk.CLOSE_S): never torn by a repeat signal
    try:
        eng.stop()
        srv.server_close()
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    log(f"[kyojin] stopped cleanly in {time.time() - t0:.1f}s")


def serve(srv, app, eng, log=print) -> None:
    """serve_forever until SIGTERM / SIGINT, then the graceful stop"""
    try:
        srv.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        graceful_stop(srv, app, eng, log)
