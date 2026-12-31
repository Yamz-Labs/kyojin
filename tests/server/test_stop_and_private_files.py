"""Ctrl-C under `kyojin launch` is the server's own graceful stop, and a saved conversation is readable by its owner only."""
import os
import signal
import stat
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
posix = pytest.mark.skipif(os.name != "posix", reason="POSIX signals and file modes")

SERVER = """
import threading, time
from kyojin_core.server import graceful
graceful.install_signals()
class M: running = [1]
class A: metrics = M(); draining = False
class E:
    def stop(self): print("checkpoints written", flush=True)
class S:
    def serve_forever(self):
        print("serving", flush=True)
        while True: time.sleep(0.02)
    def server_close(self): pass
def reply():
    while not A.draining and not app.draining: time.sleep(0.02)
    time.sleep(1.0); M.running.clear(); print("reply finished", flush=True)
app = A()
threading.Thread(target=reply, daemon=True).start()
graceful.serve(S(), app, E(), log=lambda m: None)
"""
LAUNCHER = """
import sys
from types import SimpleNamespace as N
from kyojin_core.ux import launch
hw = dict(accelerator="x", system="x", machine="x", ram_gb=1, vram_gb=0, backend="cpu")
launch.make_plan = lambda *a, **k: N(hardware=hw, model_name=None, model_id=None, model_repo=None, model_path="x", model_present=True, needs_download=False,
                                     download_gb=0.0, command=[sys.executable, "-c", sys.argv[1]])
sys.exit(launch.launch_main(N(list_models=False, dry_run=False, no_download=False, json=False, host="127.0.0.1", port=0), hw=object()))
"""


@posix
@pytest.mark.parametrize("whole_group", [True, False], ids=["ctrl-c", "kill the launcher"])
def test_a_stop_of_launch_lets_the_reply_finish_and_writes_the_checkpoints(whole_group):
    p = subprocess.Popen([sys.executable, "-c", LAUNCHER, SERVER], cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}, start_new_session=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    watchdog = threading.Timer(40, lambda: os.killpg(p.pid, signal.SIGKILL))
    watchdog.start()
    try:
        seen = ""
        while "serving\n" not in seen:
            line = p.stdout.readline()
            assert line, seen
            seen += line
        time.sleep(0.2)
        os.killpg(p.pid, signal.SIGINT) if whole_group else os.kill(p.pid, signal.SIGTERM)
        rest = p.stdout.read()
        assert rest.index("reply finished") < rest.index("checkpoints written")
        assert p.wait() == 0
    finally:
        watchdog.cancel()
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def test_the_files_of_another_account_are_left_alone(tmp_path, monkeypatch):
    """a server run once as root leaves 0600 files in the user's folder: the user's next start uses the rest and deletes nothing"""
    from kyojin_core.engine import kv_disk as K
    ns, ids = {"backend": "np"}, list(range(200))
    rows = np.arange(64 * 1024, dtype=np.float32)
    d = K.KvDisk(str(tmp_path), ns, min_tokens=1, block=1, writer=False)                  # each save is written: a queued one gives way to a longer one
    for n in (32, 64):
        assert d.save(ids, n, {"a": rows})                                             # the second reads the pages of the first
    assert d.save([*ids[::-1]], 32, {"a": rows + 1})
    d.close()
    files = sorted(p.name for p in Path(d.dir).glob("*" + K.SUFFIX))
    child = next(e for e in d.index.values() if e["deps"])
    locked, real = child["deps"][0], K.read_header

    def read_header(p):
        if p == locked:
            raise PermissionError(13, "Permission denied", p)
        return real(p)

    monkeypatch.setattr(K, "read_header", read_header)
    said = []
    again = K.KvDisk(str(tmp_path), ns, min_tokens=1, block=1, writer=False, log=said.append)
    assert sorted(p.name for p in Path(d.dir).glob("*" + K.SUFFIX)) == files and len(files) == 3
    assert [e["path"] for e in again.index.values()] == [p for p in (os.path.join(d.dir, f) for f in files) if p not in (locked, child["path"])]
    assert any("another account" in m for m in said)
    again.close()
    more = K.KvDisk(str(tmp_path), ns, min_tokens=1, block=1)                          # the chat grows: a file with its own copy of the same pages
    assert more.save(ids, 96, {"a": rows})
    more.close()
    files = sorted(p.name for p in Path(d.dir).glob("*" + K.SUFFIX))
    last = K.KvDisk(str(tmp_path), ns, min_tokens=1, block=1, writer=False)
    got = last.load(ids, 96)
    assert got is not None and np.array_equal(np.asarray(got[0]["a"]), rows)
    assert sorted(p.name for p in Path(d.dir).glob("*" + K.SUFFIX)) == files and len(files) == 4


def test_a_closed_folder_of_another_account_does_not_stop_the_saves(tmp_path, monkeypatch):
    from kyojin_core.engine import kv_disk as K
    (tmp_path / "theirs").mkdir()
    real = os.listdir

    def listdir(p):
        if str(p).endswith("theirs"):
            raise PermissionError(13, "Permission denied", str(p))
        return real(p)

    monkeypatch.setattr(os, "listdir", listdir)
    d = K.KvDisk(str(tmp_path), {"backend": "np"}, min_tokens=1, block=1)
    assert d.save(list(range(64)), 32, {"a": np.arange(64, dtype=np.float32)})
    d.close()
    assert len(list(Path(d.dir).glob("*" + K.SUFFIX))) == 1 and len(d._all_files()) == 1


@posix
def test_a_saved_conversation_is_for_its_owner_only(tmp_path):
    from kyojin_core.engine.kv_disk import KvDisk
    from kyojin_core.kv.disk import read_file, write_file
    mode = lambda p: stat.S_IMODE(os.stat(p).st_mode)
    old = os.umask(0o022)
    try:
        d = KvDisk(str(tmp_path), {"backend": "torch", "model": "m"}, writer=False)
        assert mode(d.dir) == 0o700
        os.chmod(d.dir, 0o755)                      # as an older version made it
        assert mode(KvDisk(str(tmp_path), {"backend": "torch", "model": "m"}, writer=False).dir) == 0o700
        path = os.path.join(d.dir, "x.kv")
        write_file(path, [("a", np.arange(9, dtype=np.uint8))], {"n": 1})
        assert mode(path) == 0o600
        assert list(read_file(path)[1]["a"]) == list(range(9))
    finally:
        os.umask(old)
