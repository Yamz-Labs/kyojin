# SPDX-License-Identifier: MIT
"""Where is the local server? `kyojin launch` notes the address it starts on; `kyojin connect` reads the note, so no --url is needed.

One file per port in ~/.kyojin/run: the address and the process id (the launcher turns into the server, so it is the server's).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_URL = "http://localhost:8080"


def state_dir() -> Path:
    return Path.home() / ".kyojin" / "run"


def local_url(host: str, port: int) -> str:
    """the address a client on this machine uses for a server listening on `host`"""
    if host in ("", "0.0.0.0", "127.0.0.1", "::", "::1", "localhost"):
        host = "localhost"
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def record(host: str, port: int) -> None:
    """note that this process is about to serve on host:port; a home that cannot be written is not a reason to stop a launch"""
    try:
        state_dir().mkdir(parents=True, exist_ok=True)
        (state_dir() / f"server-{port}.json").write_text(json.dumps({"url": local_url(host, port), "pid": os.getpid()}), encoding="utf-8")
    except OSError:
        pass


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except PermissionError:
        return True
    except (OSError, OverflowError):
        return False
    return True


def launched() -> list[str]:
    """addresses of the launches whose process still runs, the latest first"""
    if os.name != "posix":          # os.kill(pid, 0) is not a harmless question there
        return []
    found = []
    try:
        files = sorted(state_dir().glob("server-*.json"), key=lambda f: f.stat().st_mtime, reverse=True)
    except OSError:
        return []
    for f in files:
        try:
            note = json.loads(f.read_text(encoding="utf-8"))
            url, pid = str(note["url"]), int(note["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if pid > 0 and _alive(pid):
            found.append(url)
    return found


def find(answers) -> tuple[str, str]:
    """(address, what to tell the user or "") of the local server; `answers(url)` says whether a server replies there.

    A launched server that answers, else one on the default port, else a launched one that is still loading, else the default."""
    mine = launched()
    live = [u for u in mine if answers(u)]
    if live:
        others = f" (also running: {', '.join(live[1:])}; choose with --url)" if live[1:] else ""
        return live[0], f"using the server at {live[0]}{others}" if others or live[0] != DEFAULT_URL else ""
    if answers(DEFAULT_URL):
        return DEFAULT_URL, ""
    if mine:
        return mine[0], f"using {mine[0]}, where `kyojin launch` is still starting"
    return DEFAULT_URL, ""
