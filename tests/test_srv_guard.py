"""tools/srv_guard.sh: a leftover kyojin server (pid file or port listener) is stopped and its port freed before the next leg; foreign pids are never touched."""
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "tools" / "srv_guard.sh"
pytestmark = pytest.mark.skipif(not (os.name == "posix" and subprocess.run(["which", "lsof"], capture_output=True).returncode == 0), reason="needs lsof")

LISTENER = ("import socket,time\ns=socket.socket();s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',0));s.listen(1)\n"
            "print(s.getsockname()[1],flush=True);time.sleep(300)")


def _sh(script, **env):
    e = {**os.environ, "SRV_SETTLE_S": "1", "SRV_INT_WAIT_S": "2", "COLUMNS": "80", **env}
    return subprocess.run(["bash", "-c", f". {GUARD}; {script}"], capture_output=True, text=True, timeout=120, env=e)


def _spawn(name):
    """-> (process, port): the listener takes a free port itself and prints it once it listens (no port picked, released and lost to a neighbour; no
    deadline on how fast a busy machine starts it). argv[1] carries the marker string the guard greps in the command line"""
    p = subprocess.Popen([sys.executable, "-c", LISTENER, name], stdout=subprocess.PIPE, text=True)
    with p.stdout:
        line = p.stdout.readline()
    assert line, f"the listener died: rc {p.wait()}"
    return p, int(line)


def test_pre_launch_kills_leftover_listener_and_pidfile(tmp_path):
    p, port = _spawn("kyojin_core.server")
    pf = tmp_path / "srv.pid"; pf.write_text(str(p.pid))
    r = _sh(f"srv_pre_launch {port} {pf}")
    assert r.returncode == 0, r.stderr
    assert p.wait(timeout=10) is not None
    assert not pf.exists()
    with socket.socket() as s:
        assert s.connect_ex(("127.0.0.1", port)) != 0
    assert "leftover" in r.stderr


def test_foreign_listener_is_left_alone():
    p, port = _spawn("someone_else")
    try:
        r = _sh(f"SRV_INT_WAIT_S=1; srv_pre_launch {port}")
        assert r.returncode == 0
        assert p.poll() is None and "foreign" in r.stderr
    finally:
        p.kill(); p.wait()


def test_reap_waits_for_exit_and_port(tmp_path):
    p, port = _spawn("kyojin_core.server")
    pf = tmp_path / "srv.pid"; pf.write_text(str(p.pid))
    r = _sh(f"srv_reap {p.pid} {port} {pf}")
    assert r.returncode == 0, r.stderr
    assert p.poll() is not None and not pf.exists()
    assert "memory" in r.stderr
