"""tests/proc_guard.py on a throwaway suite run in a child pytest: a leaked process fails the test by name and is killed; a test that cleans
up, or starts nothing, passes; a server started by a module fixture is not blamed on the test that happened to set it up; an opted-out leftover dies with the session."""
import os
import re
import signal
import subprocess
import sys
import textwrap
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

SUITE = '''
import os, subprocess, sys, time, pytest

SLEEP = [sys.executable, "-c", "import time; time.sleep(120)"]


@pytest.fixture(scope="module")
def server():
    p = subprocess.Popen(SLEEP)
    yield p
    p.terminate(); p.wait()


def test_leaks_a_child(tmp_path):
    p = subprocess.Popen(SLEEP)
    (tmp_path.parent.parent / "leak1.pid").write_text(str(p.pid))


def test_leaks_a_grandchild_in_a_new_session(tmp_path):
    p = subprocess.Popen([sys.executable, "-c", "import subprocess, sys; q = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); print(q.pid, flush=True)"],
                         stdout=subprocess.PIPE, text=True, start_new_session=True)
    (tmp_path.parent.parent / "leak2.pid").write_text(p.stdout.readline().strip())
    p.wait()                                                   # the direct child is gone, its child is not


def test_cleans_up():
    p = subprocess.Popen(SLEEP)
    p.terminate(); p.wait()


def test_starts_nothing():
    assert 1 + 1 == 2


def test_uses_the_module_server(server):
    assert server.poll() is None


@pytest.mark.leaves_processes
def test_opted_out(tmp_path):
    p = subprocess.Popen(SLEEP)
    (tmp_path.parent.parent / "optout.pid").write_text(str(p.pid))
'''


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


def test_the_guard_fails_leaks_by_name_and_kills_them(tmp_path):
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "conftest.py").write_text(f"import sys\nsys.path.insert(0, {ROOT!r})\nfrom tests.proc_guard import *  # noqa\n"
                                       "from tests.proc_guard import _no_leaked_processes  # noqa\n")
    (suite / "test_x.py").write_text(textwrap.dedent(SUITE))
    base = tmp_path / "base"
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", "--basetemp", str(base), str(suite)],
                       cwd=str(tmp_path), capture_output=True, text=True, timeout=120)
    out = r.stdout + r.stderr
    errored = set(re.findall(r"ERROR [^ ]*::(test_\w+)", out))
    assert errored == {"test_leaks_a_child", "test_leaks_a_grandchild_in_a_new_session"}, out[-3000:]
    # leaks error at teardown, the module server is not blamed; a plugin of the interpreter may add a warning count to the summary line
    assert re.search(r"6 passed, (\d+ warnings?, )?2 errors", out) and "[proc guard]" not in out, out[-3000:]
    assert "left 1 process(es) running" in out
    for f in ("leak1.pid", "leak2.pid"):
        pid = int((tmp_path / f).read_text())
        t0 = time.time()
        while _alive(pid) and time.time() - t0 < 5:
            time.sleep(0.05)
        assert not _alive(pid), f"{f}: pid {pid} still running"
    opt = int((tmp_path / "optout.pid").read_text())                     # the opt-out is not blamed, yet it does not outlive the session
    t0 = time.time()
    while _alive(opt) and time.time() - t0 < 5:
        time.sleep(0.05)
    assert not _alive(opt)


SIBLING_SUITE = '''
import subprocess, sys, time


def test_runs_while_the_launching_shell_starts_things():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])   # arms the guard's window, like a server test
    time.sleep(1.5)                                            # the shell's own `sleep` siblings come and go meanwhile
    p.terminate(); p.wait()


def test_leaks_an_orphan_in_the_shared_group(tmp_path):
    p = subprocess.Popen([sys.executable, "-c", "import subprocess, sys; q = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); print(q.pid, flush=True)"],
                         stdout=subprocess.PIPE, text=True)
    (tmp_path.parent.parent / "orphan.pid").write_text(p.stdout.readline().strip())
    p.wait()                                                   # re-parented to init, still in pytest's (= the shell's) group
'''


def test_siblings_of_a_background_pytest_are_not_blamed_orphans_are(tmp_path):
    """pytest in the background of a non-interactive shell shares the shell's process group; the shell's own children started during a test
    (a poll loop's `sleep`) are not the test's leak, an orphan of the test in that same group still is"""
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "conftest.py").write_text(f"import sys\nsys.path.insert(0, {ROOT!r})\nfrom tests.proc_guard import *  # noqa\n"
                                       "from tests.proc_guard import _no_leaked_processes  # noqa\n")
    (suite / "test_s.py").write_text(textwrap.dedent(SIBLING_SUITE))
    out = tmp_path / "out.txt"
    cmd = (f"{sys.executable} -m pytest -q -p no:cacheprovider -rfE --basetemp {tmp_path / 'base'} {suite} > {out} 2>&1 & pid=$!; "
           "while kill -0 $pid 2>/dev/null; do sleep 0.3; done; wait $pid")
    subprocess.run(["bash", "-c", cmd], cwd=str(tmp_path), timeout=120, start_new_session=True)
    text = out.read_text()
    errored = set(re.findall(r"ERROR [^ ]*::(test_\w+)", text))
    assert errored == {"test_leaks_an_orphan_in_the_shared_group"}, text[-3000:]
    assert "sleep 0.3" not in text, text[-3000:]
    pid = int((tmp_path / "orphan.pid").read_text())
    t0 = time.time()
    while _alive(pid) and time.time() - t0 < 5:
        time.sleep(0.05)
    assert not _alive(pid)


NEIGHBOUR = '''
import os, subprocess, sys, time
d, suite, base = sys.argv[1:]
SLEEP = [sys.executable, "-c", "import time; time.sleep(120)"]
if os.fork() == 0:                                             # another pytest worker of the same process group: a live child and a daemonized server
    os.environ["PYTEST_PROC_OWNER"] = "1/2"
    time.sleep(1.5)                                            # after the first `ps` snapshot of the suite's test: what it starts is new to the guard
    child = subprocess.Popen(SLEEP)
    out = subprocess.run([sys.executable, "-c", f"import subprocess; print(subprocess.Popen({SLEEP!r}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)"], capture_output=True, text=True).stdout
    open(d + "/pids.tmp", "w").write(f"{child.pid} {out.strip()}")
    os.rename(d + "/pids.tmp", d + "/pids")
    time.sleep(120)
    os._exit(0)
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", "--basetemp", base, suite], capture_output=True, text=True)
print(r.stdout + r.stderr, flush=True)
'''

NEIGHBOUR_SUITE = '''
import os, subprocess, sys, time


def test_starts_and_stops_a_child_while_the_neighbour_works():
    subprocess.run([sys.executable, "-c", "pass"])
    t0 = time.time()
    while not os.path.exists(PIDS) and time.time() - t0 < 60:
        time.sleep(0.02)
    assert os.path.exists(PIDS)
'''


def test_the_processes_of_a_neighbour_in_the_same_group_are_neither_blamed_nor_killed(tmp_path):
    """the workers of a parallel run share one process group: a guard that trusted the group killed the children of the other workers"""
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "conftest.py").write_text(f"import sys\nsys.path.insert(0, {ROOT!r})\nfrom tests.proc_guard import *  # noqa\n"
                                       "from tests.proc_guard import _no_leaked_processes  # noqa\n")
    (suite / "test_n.py").write_text(f"PIDS = {str(tmp_path / 'pids')!r}\n" + NEIGHBOUR_SUITE)
    (tmp_path / "group.py").write_text(NEIGHBOUR)
    out = tmp_path / "out.txt"
    with open(out, "w") as f:
        p = subprocess.Popen([sys.executable, str(tmp_path / "group.py"), str(tmp_path), str(suite), str(tmp_path / "base")], cwd=str(tmp_path), stdout=f, stderr=f,
                             start_new_session=True)
    try:
        p.wait(timeout=120)
        text = out.read_text()
        assert "1 passed" in text and "ERROR" not in text, text[-3000:]
        child, orphan = map(int, (tmp_path / "pids").read_text().split())
        assert _alive(child) and _alive(orphan)
    finally:
        os.killpg(p.pid, signal.SIGKILL)


def test_a_reused_pid_is_not_a_survivor(monkeypatch):
    """a child that ended gave its pid back: a stranger that got it since (alone, or as the leader of its own group) is not ours; the orphans of a child
    that led its own group still are"""
    from tests import proc_guard as G
    me, group = os.getpid(), os.getpgid(0)
    far = 10 ** 7                                                  # above any real pid
    tab = {1: (0, 1, "init"), me: (1, group, "pytest"), far: (1, far, "stranger"), far + 1: (far, far, "its child"), far + 2: (1, far + 3, "orphan of our leader")}
    monkeypatch.setattr(G, "_table", lambda: tab)
    assert G.survivors([far, far + 3], {me}) == {far + 2: "orphan of our leader"}


LAUNCHER = '''
import os, subprocess, sys, time
d, suite, base = sys.argv[1:]
os.environ.pop("PYTEST_PROC_OWNER", None)                      # a fleet launcher: no pytest started it
run = subprocess.Popen([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", "--basetemp", base, suite])
time.sleep(1.5)                                                # after the first `ps` snapshot of the suite's test
start = "import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid)"
open(d + "/pids.tmp", "w").write(subprocess.run([sys.executable, "-c", start], capture_output=True, text=True).stdout)      # `nohup ... &`: an orphan of this group
os.rename(d + "/pids.tmp", d + "/pids")
run.wait()
'''


def test_a_detached_watcher_of_the_process_that_launched_pytest_is_not_blamed(tmp_path):
    """the launcher leads the group and is pytest's ancestor; what it detaches meanwhile has its environment, without our tag"""
    suite = tmp_path / "suite"
    suite.mkdir()
    (suite / "conftest.py").write_text(f"import sys\nsys.path.insert(0, {ROOT!r})\nfrom tests.proc_guard import *  # noqa\n"
                                       "from tests.proc_guard import _no_leaked_processes  # noqa\n")
    (suite / "test_n.py").write_text(f"PIDS = {str(tmp_path / 'pids')!r}\n" + NEIGHBOUR_SUITE)
    (tmp_path / "launcher.py").write_text(LAUNCHER)
    out = tmp_path / "out.txt"
    with open(out, "w") as f:
        p = subprocess.Popen([sys.executable, str(tmp_path / "launcher.py"), str(tmp_path), str(suite), str(tmp_path / "base")], cwd=str(tmp_path), stdout=f, stderr=f,
                             start_new_session=True)
    try:
        p.wait(timeout=120)
        text = out.read_text()
        assert "1 passed" in text and "ERROR" not in text, text[-3000:]
        assert _alive(int((tmp_path / "pids").read_text()))
    finally:
        os.killpg(p.pid, signal.SIGKILL)
