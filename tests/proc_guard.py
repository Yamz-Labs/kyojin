# SPDX-License-Identifier: MIT
"""Process guard for the test suite: a test must not leave a process behind (a toy server, a fake server, a sleeper).

Cheap path: the spawn entry points (subprocess's fork_exec / posix_spawn, _posixsubprocess.fork_exec used by multiprocessing, os.fork,
os.posix_spawn[p]) are wrapped to note that the running test started a child; a test that started none costs nothing. A test that did gets,
at its teardown (after every function-scoped fixture of its own has closed), one `ps` scan: every live process that is a descendant of
this pytest, or in a group one of its children led, or an orphan of its own process group that carries its tag, and that did not exist
before its first spawn, is a survivor. The process group alone proves nothing: the workers of a parallel run, a pytest started by a test and
the shell's other jobs all share one, and a guard that trusted it killed the children of its neighbours (their tests failed at random). So
each pytest puts a tag in its environment (OWNER), which its children inherit. Survivors are killed (SIGTERM, then SIGKILL after KYOJIN_TEST_PROC_GRACE_S, 3 s) and
the test errors at teardown, naming them. Processes started outside a test (module / session fixtures) are checked at session end.

Not covered: a pytest killed from outside (timeout -9, a closed terminal) never reaches teardown. KYOJIN_TEST_PROC_GUARD=0 turns the per-test check off (to tell a guard failure from a test failure). Opt-out for one test:
@pytest.mark.leaves_processes (none needs it today): not blamed, still killed at session end."""
from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time

import _posixsubprocess
import pytest

_lock = threading.Lock()
_window = {"on": False, "spawned": [], "before": None}        # the running test: pids it started, the process table before its first spawn
_outside = {"spawned": [], "before": None}                    # spawns outside any test window (module / session fixtures)
_opted_out = {}                                               # {pid: command} of @leaves_processes tests: never blamed, still reaped at session end
OWNER = "PYTEST_PROC_OWNER"                                   # "<outer pytest>/<this pytest>": a pytest run by a test is still the test's


def _table():
    """{pid: (ppid, pgid, command)} of the live processes (zombies and processes already exiting excluded): `ps` exists on macOS and Linux, no psutil needed"""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,pgid=,stat=,command="], capture_output=True, text=True, check=False).stdout
    tab = {}
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 4 or parts[3].startswith("Z") or (sys.platform == "darwin" and "E" in parts[3]):
            continue
        tab[int(parts[0])] = (int(parts[1]), int(parts[2]), parts[4] if len(parts) > 4 else "")
    return tab


def _owner(pid):
    """the OWNER tag in the environment `pid` was started with; "" when that environment is readable and has none; None when it cannot be told (macOS
    hides that of system binaries; an emptied environment has no PATH either)"""
    try:
        if os.path.isdir("/proc/self"):
            with open(f"/proc/{pid}/environ", "rb") as f:
                text = f.read().replace(b"\0", b" ").decode(errors="replace")
        else:
            text = subprocess.run(["ps", "-E", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True, errors="replace", check=False).stdout
    except OSError:
        return None
    tags = re.findall(rf"(?:^|\s){OWNER}=(\S+)", text)
    if tags:
        return tags[-1]
    return "" if re.search(r"(?:^|\s)PATH=", text) else None


_in_table = threading.local()


def _note(pid_or_none=None):
    """called just BEFORE a spawn (pid None: snapshot) and AFTER it (the child's pid)"""
    if getattr(_in_table, "busy", False):                      # our own `ps` call
        return
    rec = _window if _window["on"] else _outside
    with _lock:
        if pid_or_none is None:
            if rec["before"] is None:
                _in_table.busy = True
                try:
                    rec["before"] = set(_table())
                finally:
                    _in_table.busy = False
        elif pid_or_none > 0:
            rec["spawned"].append(pid_or_none)


def _wrap(fn):
    def spawn(*a, **k):
        _note()
        pid = fn(*a, **k)
        if isinstance(pid, int):
            _note(pid)
        return pid
    spawn.__wrapped__ = fn
    return spawn


def install():
    """wrap the spawn entry points once (idempotent)"""
    if getattr(subprocess, "_kyojin_proc_guard", False):
        return
    subprocess._kyojin_proc_guard = True
    if hasattr(subprocess, "_fork_exec"):
        subprocess._fork_exec = _wrap(subprocess._fork_exec)
    _posixsubprocess.fork_exec = _wrap(_posixsubprocess.fork_exec)
    for name in ("posix_spawn", "posix_spawnp", "fork"):
        if hasattr(os, name):
            setattr(os, name, _wrap(getattr(os, name)))


def _foreign(pid, tab, mine, group):
    """True when `pid`, in our process group but not our descendant, was started by somebody else. A live ancestor in the group that is not an
    orphan (the group's leader, one of our own ancestors) owns it; an orphan belongs to the pytest whose tag it carries, and to nobody here when its
    environment shows none (a launcher's `nohup ... &`). An orphan whose environment cannot be read is ours only when nobody else in the group can
    have started it."""
    ancestors, p = set(), os.getpid()
    while p in tab and p not in ancestors:
        ancestors.add(p)
        p = tab[p][0]
    top, seen = pid, set()
    while tab[top][0] in tab and tab[tab[top][0]][1] == group and top not in seen:
        seen.add(top)
        top = tab[top][0]
    if top == group or top in ancestors:
        return True
    own, me = _owner(pid), os.environ.get(OWNER)
    tag = own or _owner(top)
    if tag and me:
        return not (tag + "/").startswith(me + "/")
    if me and "" in (own, tag):
        return True
    return any(g == group and q not in mine and q not in ancestors and q not in seen | {pid, top} for q, (_, g, _) in tab.items())


def survivors(spawned, before):
    """live processes this window started (see the module doc), never pytest itself or a process that existed before"""
    _in_table.busy = True
    try:
        tab = _table()
        me, group = os.getpid(), os.getpgid(0)
        kids = {}
        for pid, (ppid, _, _) in tab.items():
            kids.setdefault(ppid, []).append(pid)
        roots, seen = [me], set()                              # a live child of ours has us as its parent: a pid of `spawned` that has not was reused
        while roots:
            p = roots.pop()
            if p not in seen:
                seen.add(p)
                roots += kids.get(p, [])
        old = set(before or ()) | {me}
        leaders = {p for p in spawned if p not in tab or p in seen}   # a start_new_session child leads its group: its orphaned children keep that pgid
        found = seen | {p for p, (_, g, _) in tab.items() if g in leaders}
        found |= {p for p, (_, g, _) in tab.items() if g == group and p not in found and p not in old and not _foreign(p, tab, seen, group)}
    finally:
        _in_table.busy = False
    return {p: tab[p][2] for p in sorted(found - old) if p in tab and "ps -A -o pid=" not in tab[p][2]}


def reap(found, grace_s=None):
    """SIGTERM every survivor (its own group too when it leads one), then SIGKILL what is left after grace_s"""
    grace_s = float(os.environ.get("KYOJIN_TEST_PROC_GRACE_S") or 3) if grace_s is None else grace_s
    group = os.getpgid(0)

    def send(sig):
        for p in found:
            try:
                if os.getpgid(p) == p and p != group:
                    os.killpg(p, sig)
                else:
                    os.kill(p, sig)
            except (ProcessLookupError, PermissionError):
                pass

    send(signal.SIGTERM)
    t0 = time.time()
    while time.time() - t0 < grace_s:
        alive = []
        for p in found:
            try:
                os.waitpid(p, os.WNOHANG)                     # our own child: reap it, else it lingers as a zombie
            except ChildProcessError:
                pass
            try:
                os.kill(p, 0)
                alive.append(p)
            except ProcessLookupError:
                pass
        if not alive:
            return
        time.sleep(0.05)
    send(signal.SIGKILL)


def _describe(found):
    return "; ".join(f"pid {p}: {c[:160]}" for p, c in found.items())


def pytest_configure(config):
    install()
    os.environ[OWNER] = f"{os.environ[OWNER]}/{os.getpid()}" if os.environ.get(OWNER) else str(os.getpid())
    config.addinivalue_line("markers", "leaves_processes: the proc guard does not check this test")


@pytest.fixture(autouse=True)
def _no_leaked_processes(request):
    """autouse, function scope: set up first and torn down last among the test's function fixtures. KYOJIN_TEST_PROC_GUARD=0 turns it off."""
    if os.environ.get("KYOJIN_TEST_PROC_GUARD") == "0":
        yield
        return
    with _lock:
        _window.update(on=True, spawned=[], before=None)
    yield
    with _lock:
        spawned, before = list(_window["spawned"]), _window["before"]
        _window.update(on=False, spawned=[], before=None)
    if before is None:
        return
    if request.node.get_closest_marker("leaves_processes"):
        _opted_out.update(survivors(spawned, before))
        return
    found = survivors(spawned, before)
    if found:
        reap(found)
        pytest.fail(f"{request.node.nodeid} left {len(found)} process(es) running (killed now): {_describe(found)}", pytrace=False)


def pytest_sessionfinish(session, exitstatus):
    """nothing a test or a fixture started outlives the session: opted-out leftovers are reaped quietly, any other survivor fails the run"""
    now = _table() if _opted_out else {}
    quiet = {p: c for p, c in _opted_out.items() if p in now and now[p][2] == c}      # the same process still, not a reused pid
    found = {}
    if _outside["before"] is not None:
        found = {p: c for p, c in survivors(_outside["spawned"], _outside["before"]).items() if p not in quiet}
    if quiet:
        reap(quiet, grace_s=1)
    if found:
        reap(found)
        print(f"\n[proc guard] processes started by module / session fixtures were still running at session end (killed now): {_describe(found)}")
        session.exitstatus = 1
