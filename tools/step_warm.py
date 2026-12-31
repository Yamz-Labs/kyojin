#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The served decode step of a real model, timed without loading it again. Each version (source tree + environment) lives in its own resident process.
usage, under the lock of the card: step_warm.py PACK TREE_OLD TREE_NEW [--rows 1,8] [--ctx 1024] [--seconds 6] [--trace]     (TREE_OLD alone: only its ms)
A resident loads its pack once, then reads the same steps again when asked (step_time.TorchSteps / MlxSteps). Two versions are loaded one after the other, then read by turns
A B B A. It is on the card only while its client is connected: when the client ends or dies the resident copies what changed to host memory and gives the card back, 0 bytes left
on CUDA; the next question puts everything back under the same addresses, captured graphs included (step_warm_mem.c). MLX has no such way out: a resident there leaves when the
memory of the machine runs low. All: exit after KYOJIN_WARM_IDLE_S (300) without a question, or when the free host memory is under a floor. 0: a resident ends with its client,
for a machine that lets no process use the card once the command that started it has ended.
Two versions that do not fit together share the pages of their identical weights; when that is not enough they take the card in turn.
Changed source, kernel library or environment = another resident; the old ones leave by age when room is needed. Sockets and logs: KYOJIN_WARM_DIR."""
import argparse
import array
import collections
import contextlib
import ctypes
import faulthandler
import glob
import hashlib
import json
import math
import mmap
import os
import resource
import select
import signal
import socket
import statistics as st
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MAC = sys.platform == "darwin"
DIR = os.path.expanduser(os.environ.get("KYOJIN_WARM_DIR") or "~/.cache/kyojin-warm")
IDLE_S = float(os.environ.get("KYOJIN_WARM_IDLE_S", "300"))
KEEP = int(os.environ.get("KYOJIN_WARM_KEEP", "3"))                              # residents of one card
ROOM = 4096                                                                      # tokens a user may add after its prompt


def host_memory():
    """(bytes a new process can take, all bytes)"""
    if MAC:
        v = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        n = {k.strip(): int(x.strip(" .")) for k, _, x in (q.partition(":") for q in v.splitlines()[1:]) if x.strip(" .").isdigit()}
        tot = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout)
        return sum(n.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")) * os.sysconf("SC_PAGE_SIZE"), tot
    m = dict(q.split(":") for q in open("/proc/meminfo"))
    return int(m["MemAvailable"].split()[0]) << 10, int(m["MemTotal"].split()[0]) << 10


def low(need=0):
    free, tot = host_memory()
    return free - need < tot * (0.3 if MAC else 0.2)


# ----------------------------------------------------------------------------------------------------------------------------------- the pages of the card
CHECKPOINT = """
import ctypes, sys
L = ctypes.CDLL("libcuda.so.1"); L.cuInit(0); pid = int(sys.argv[1])
for f in sys.argv[2:]:
    e = getattr(L, "cuCheckpointProcess" + f)(pid, ctypes.byref((ctypes.c_ulonglong * 16)()))
    if e: sys.exit("%s %d" % (f, e))
"""


class Pages:
    """every device block of this process: where it is, its copy in host memory, a checksum of it"""

    def __init__(self):
        import torch
        self.t = torch
        self.L = ctypes.CDLL(None) if "step_warm_mem" in os.environ.get("LD_PRELOAD", "") else None
        self.b, self.fds, self.on, self.asleep, self.early = {}, [], True, False, None            # address -> {n, img: host address or 0, at: (fd index, offset), sum}
        self.cuda = not getattr(torch.version, "hip", None)
        self.libc = ctypes.CDLL(None, use_errno=True)
        self.libc.mmap.restype = ctypes.c_void_p
        self.libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        self.libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    def call(self, f, *a):
        e = getattr(self.L, "warm_" + f)(*a)
        if e:
            raise RuntimeError(f"warm_{f}: error {e}")

    def blocks(self):
        P, N = (ctypes.c_size_t * 65536)(), (ctypes.c_size_t * 65536)()
        now = {P[i]: N[i] for i in range(self.L.warm_list(P, N, 65536))}
        self.b = {p: self.b[p] if p in self.b and self.b[p]["n"] == n else {"n": n, "img": 0, "at": None, "sum": None} for p, n in now.items()}
        return self.b

    def sums(self, which=None):
        """address -> checksum of the bytes on the card (each 8-byte word times an odd number of its own)"""
        t, out, C = self.t, [], 4 << 20
        dev = t.device("cuda", t.cuda.current_device())
        odd = t.arange(C, device=dev, dtype=t.int64) * 0x1E3779B97F4A7C15 * 2 + 1
        ps = list(which if which is not None else self.blocks())
        for p in ps:
            n = self.b[p]["n"]
            x = t.empty(0, dtype=t.int64, device=dev).set_(t._C._construct_storage_from_data_pointer(p, dev, n), 0, (n // 8,))
            out.append(sum(((y * odd[:y.numel()]).sum() * (2 * k + 1) for k, y in enumerate(x.split(C))), t.zeros((), dtype=t.int64, device=dev)))
        return dict(zip(ps, t.stack(out).tolist())) if out else {}

    def host(self, need):
        """host memory for the blocks `need`: one anonymous file, that another resident can map too"""
        o, n, a = 0, sum(self.b[p]["n"] for p in need), 0
        if self.early:
            self.early.join()
            fd, a = self.fds[0]
            if os.fstat(fd).st_size < n:
                self.libc.munmap(ctypes.c_void_p(a), ctypes.c_size_t(os.fstat(fd).st_size))
                a = 0
            else:
                os.ftruncate(fd, n)
            self.early = None
        if not a:
            fd = os.memfd_create("step_warm")
            os.ftruncate(fd, n)
            a = self.map(fd)
        for p in need:
            self.b[p].update(img=a + o, at=([f for f, _ in self.fds].index(fd), o))
            o += self.b[p]["n"]

    def prepare(self, n):
        """n bytes of host memory touched while the pack loads: the first copy of 13 GB waits seconds for them otherwise"""
        if not self.L or not n:
            return
        fd = os.memfd_create("step_warm")
        os.ftruncate(fd, n)
        a = self.map(fd)
        self.early = threading.Thread(target=lambda: self.libc.madvise(a, n, 23), daemon=True)           # MADV_POPULATE_WRITE; ctypes lets the loader run
        self.early.start()

    def map(self, fd):
        n = os.fstat(fd).st_size
        a = self.libc.mmap(None, n, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, fd, 0)
        if a in (None, ctypes.c_void_p(-1).value):
            raise MemoryError("mmap of the host copy")
        self.libc.madvise(a, n, 14)
        self.fds.append((fd, a))
        return a

    def out(self):
        """off the card; only blocks that changed since their host copy are copied"""
        if self.L is None or not self.on:
            return
        self.t.cuda.synchronize()
        now = self.sums()
        self.blocks()                                                           # the checksum itself may have taken a block
        need = [p for p, b in self.b.items() if not b["img"]]
        if need:
            self.host(need)
        for p, b in self.b.items():
            if p not in now or b["sum"] != now[p] or p in need:
                self.call("save", ctypes.c_size_t(p), ctypes.c_void_p(b["img"]))
                b["sum"] = now.get(p)
        self.call("sync")
        for p in self.b:
            self.call("drop", ctypes.c_size_t(p))
        self.on = False
        if self.cuda:                                                           # what is left (context, code, graphs: 0.4 GB) leaves too
            self.asleep = self.point("Lock", "Checkpoint")

    def point(self, *f):
        r = subprocess.run([sys.executable, "-S", "-c", CHECKPOINT, str(os.getpid()), *f], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "LD_PRELOAD"})
        if r.returncode:
            print("checkpoint:", r.stderr[-300:], flush=True)
        return not r.returncode

    def wake(self):
        if self.asleep:
            if not self.point("Restore", "Unlock"):
                raise RuntimeError("the context did not come back")
            self.asleep = False

    def back(self, pages):
        """on the card again. pages: {address: fd of the pages of another resident that hold the same bytes}"""
        self.wake()
        try:
            for p, fd in pages.items():
                self.call("adopt", ctypes.c_size_t(p), fd)
            own = [p for p in self.b if p not in pages]
            for p in own:
                self.call("make", ctypes.c_size_t(p))
        except RuntimeError:                                                    # it does not fit
            for p in self.b:
                self.L.warm_drop(ctypes.c_size_t(p))
            if self.cuda:
                self.asleep = self.point("Lock", "Checkpoint")
            raise
        for p in own:
            self.call("fill", ctypes.c_size_t(p), ctypes.c_void_p(self.b[p]["img"]))
        self.call("sync")
        self.on = True
        if not self.cuda:                                                       # the card is host memory: one copy is enough
            for fd, a in self.fds:
                self.libc.munmap(ctypes.c_void_p(a), ctypes.c_size_t(os.fstat(fd).st_size))
                os.close(fd)
            self.fds = []
            for b in self.b.values():
                b.update(img=0, at=None, sum=None)


# --------------------------------------------------------------------------------------------------------------------------------------------- the resident
class Resident:
    def __init__(self, a):
        self.a, self.S, self.P, self.still = a, None, None, {}

    def load(self, host=0):
        t = [time.perf_counter()]
        import step_time as M
        if MAC:
            self.S = M.MlxSteps(self.a, self.a.rows, ROOM)
        else:
            self.P = Pages()
            self.P.prepare(host)
            self.S = M.TorchSteps(self.a, self.a.rows, ROOM)
        t.append(time.perf_counter())
        before = self.P.sums() if self.P and self.P.L else {}
        for R in self.a.rows:                                                   # prompts, captures
            self.S.read(R, 4)
        t.append(time.perf_counter())
        if before:                                                              # bytes that neither prompts nor steps wrote: the weights
            now = self.P.sums()
            self.still = {p: s for p, s in before.items() if s and now.get(p) == s}
        return {"load_s": round(t[1] - t[0], 2), "first_s": round(t[2] - t[1], 2)}

    def op_hello(self, q, fds):
        return {"loaded": self.S is not None, "on": bool(self.S) and (self.P is None or self.P.on), "pages": bool(self.P and self.P.L and self.P.cuda)}

    def op_load(self, q, fds):
        return self.load(q["host"])

    def op_read(self, q, fds):
        return {"ms": self.S.read(q["rows"], q["n"]), "note": self.S.why(q["rows"])}

    def op_trace(self, q, fds):
        if not self.P.cuda:
            return {"us": {}}                                                    # torch sees no kernel on ROCm
        self.S.read(q["rows"], 1)
        s = self.S.traced(q["n"])
        k = collections.Counter()
        for x in s:
            for b, e, name in x:
                k[name] += (e - b) / len(s)
        return {"us": dict(k)}

    def op_weights(self, q, fds):
        """what another version may share: [address, bytes, checksum]"""
        return {"w": [[p, self.P.b[p]["n"], s] for p, s in self.still.items() if p in self.P.b]}

    def op_export(self, q, fds):
        f = []
        for p in q["p"]:
            fd = ctypes.c_int(-1)
            self.P.call("export", ctypes.c_size_t(p), ctypes.byref(fd))
            f.append(fd.value)
        return {"_fds": f}

    def op_pages(self, q, fds):
        """the fds of the other version for the addresses q[p], kept for the next `in`"""
        self.pages = {**getattr(self, "pages", {}), **dict(zip(q["p"], fds))}
        return {}

    def op_images(self, q, fds):
        """where the host copy of the addresses q[p] is, with the files"""
        used = sorted({self.P.b[p]["at"][0] for p in q["p"] if self.P.b[p]["img"]})
        return {"at": [self.P.b[p]["at"] if self.P.b[p]["img"] else None for p in q["p"]], "files": used, "_dup": [self.P.fds[i][0] for i in used]}

    def op_take(self, q, fds):
        """use the host copies of the other version for the weights that have none here"""
        m = {}
        for i, fd in zip(q["files"], fds):
            m[i] = (self.P.map(fd), len(self.P.fds) - 1)
        for p, s, at in zip(q["p"], q["sum"], q["at"]):
            if at and not self.P.b[p]["img"]:
                self.P.b[p].update(img=m[at[0]][0] + at[1], at=(m[at[0]][1], at[1]), sum=s)
        return {}

    def op_in(self, q, fds):
        t, pages = time.perf_counter(), getattr(self, "pages", {})
        self.pages = {}
        if self.P and self.P.L and not self.P.on:
            try:
                self.P.back(pages)
            finally:
                for fd in pages.values():
                    os.close(fd)
        return {"s": round(time.perf_counter() - t, 2), "shared": len(pages)}

    def op_wake(self, q, fds):
        if self.P and self.P.L:
            self.P.wake()
        return {}

    def op_check(self, q, fds):
        """weights that are no longer what was loaded: a kernel wrote over them"""
        now = self.P.sums([p for p in self.still if p in self.P.b]) if self.still else {}
        bad = [p for p, s in now.items() if s != self.still[p]]
        for p in bad:
            del self.still[p]
        return {"bad": len(bad)}

    def op_out(self, q, fds):
        t = time.perf_counter()
        if self.P and self.S:
            self.P.out()
        return {"s": round(time.perf_counter() - t, 2)}

    def op_quit(self, q, fds):
        self.end("asked to")

    def end(self, why, rc=0, path=None):
        print(time.strftime("%T"), "end:", why, flush=True)
        if path:
            for f in (path, path[:-5] + ".holder"):
                with contextlib.suppress(OSError):
                    os.unlink(f)
        os._exit(rc)

    def serve(self, path):
        """one client at a time; its connection is its hold of the card"""
        srv = socket.socket(socket.AF_UNIX)
        with contextlib.suppress(OSError):
            os.unlink(path)
        srv.bind(path)
        srv.listen(64)
        used, busy = time.time(), [None]

        def watch():                                                            # the client died while a step hangs: give the card back all the same
            gone = None
            while True:
                time.sleep(0.5)
                c = busy[0]
                gone = (gone or time.time()) if c is not None and hung_up(c) else None
                if gone and time.time() - gone > 12:
                    self.end("the client died and the step did not end", 3)
        threading.Thread(target=watch, daemon=True).start()
        while True:
            if not select.select([srv], [], [], min(5, max(IDLE_S, 0.1)))[0]:
                if time.time() - used > max(IDLE_S, 20 * (IDLE_S <= 0)) or self.S and low():
                    self.end("idle" if not (self.S and low()) else "the memory of the machine runs low", path=path)
                continue
            c, _ = srv.accept()
            busy[0] = c
            if hasattr(socket, "SO_PEERCRED"):                                  # who this process works for: a watchman of the card can check that this client holds it
                with open(path[:-5] + ".holder", "w") as f:
                    f.write(str(array.array("i", c.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[0]))
            try:
                while True:
                    q, fds = receive(c)
                    if q is None:
                        break
                    try:
                        r = getattr(self, "op_" + q["op"])(q, fds)
                    except Exception as e:                                      # noqa: BLE001
                        traceback.print_exc()
                        r = {"error": f"{type(e).__name__}: {e}"[:400], "fatal": q["op"] != "in"}
                    dup, own = r.pop("_dup", []), r.pop("_fds", [])
                    send(c, r, dup or own)
                    for fd in own:
                        os.close(fd)
                    if r.get("fatal"):
                        self.end("an error", 1, path)
            except OSError:
                pass
            if IDLE_S <= 0:
                self.end("its client is done", path=path)
            if self.P and self.S:
                if self.P.L is None:                                            # no way off the card but the end
                    self.end("no way off the card", path=path)
                self.P.out()
                if self.P.cuda and not self.P.asleep:                           # the runtime refused the checkpoint: 0.4 GB would stay
                    self.end("the checkpoint was refused", path=path)
            busy[0] = None
            with contextlib.suppress(OSError):
                os.unlink(path[:-5] + ".holder")
            c.close()
            used = time.time()


def hung_up(c):
    p = select.poll()
    p.register(c, select.POLLHUP | getattr(select, "POLLRDHUP", 0))
    return bool(p.poll(0))


def send(c, q, fds=()):
    """one JSON line, its fds in groups (253 at most travel together)"""
    fds = list(fds)
    c.sendall(json.dumps({**q, "nfds": len(fds)}).encode() + b"\n")
    for i in range(0, len(fds), 200):
        c.sendmsg([b"F"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds[i:i + 200]))])


def receive(c):
    b = b""
    while not b.endswith(b"\n"):                                                 # strictly one answer per question: nothing follows the line but its fds
        x = c.recv(1) if not b else c.recv(1 << 20, socket.MSG_PEEK)
        if not x:
            return None, []
        if b:
            k = x.find(b"\n")
            x = c.recv(k + 1 if k >= 0 else len(x))
        b += x
    q, fds = json.loads(b), []
    while len(fds) < q["nfds"]:
        _, anc, _, _ = c.recvmsg(1, socket.CMSG_SPACE(200 * 4))
        for _, _, d in anc:
            fds += array.array("i", d[:len(d) - len(d) % 4])
        if not anc:
            raise OSError("no fds came")
    return q, fds


# ----------------------------------------------------------------------------------------------------------------------------------------------- the client
def version(tree, env):
    """one word for everything a resident read at its start: the sources and libraries of the tree, the tools, the environment"""
    h = hashlib.sha1(json.dumps(sorted((k, v) for k, v in env.items() if k.startswith(("KYOJIN_", "MLX_", "PYTORCH_", "CUDA", "HIP", "LD_", "HSA_", "ROC")))).encode())
    fs = sorted(glob.glob(tree + "/kyojin_core/**/*", recursive=True)) + [os.path.join(HERE, f) for f in ("step_time.py", "step_warm.py", "step_warm_mem.c")]
    for f in fs + [env[k] for k in ("KYOJIN_EXT_SO",) if env.get(k)]:
        if "__pycache__" in f or "/tmp_" in f or not os.path.isfile(f):
            continue
        s = os.stat(f)
        h.update(f.replace(tree, "").encode())
        h.update(open(f, "rb").read() if s.st_size < 2 << 20 else f"{s.st_size} {s.st_mtime_ns}".encode())
    return h.hexdigest()[:12]


def shim():
    """step_warm_mem.so, built when the source changed; '' where it cannot be"""
    src = os.path.join(HERE, "step_warm_mem.c")
    so = f"{DIR}/step_warm_mem.{hashlib.sha1(open(src, 'rb').read()).hexdigest()[:8]}.so"
    if not os.path.exists(so):
        r = subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", f"{so}.{os.getpid()}", src, "-ldl", "-lpthread"], capture_output=True, text=True)
        if r.returncode:
            print("step_warm: no compiler for step_warm_mem.c, every question loads again:", r.stderr[-200:], file=sys.stderr)
            return ""
        os.replace(f"{so}.{os.getpid()}", so)
    return so


class Version:
    """the client side of one resident"""

    def __init__(self, name, tree, pack, rows, ctx=1024, env=None, python=None, card="card", text=""):
        self.name, self.tree, self.pack, self.card = name, os.path.abspath(tree), pack, card
        self.env = {**os.environ, **(env or {}), "PYTHONPATH": self.tree, "BD_SRC": self.tree}
        self.python = python or sys.executable
        self.size = sum(os.path.getsize(f) for f in (glob.glob(pack + "/*") if os.path.isdir(pack) else [pack]) if f.endswith((".safetensors", ".gguf")))
        self.arg = [pack, ",".join(map(str, sorted(rows, key=lambda R: (isinstance(R, str), str(R).zfill(8))))), str(ctx), text]
        self.key = hashlib.sha1((version(self.tree, self.env) + json.dumps([self.python, *self.arg])).encode()).hexdigest()[:12]
        self.path = f"{DIR}/{card}.{self.key}.sock"
        self.c = None

    def rename(self, x):
        self.key = hashlib.sha1((self.key + x).encode()).hexdigest()[:12]
        self.path = f"{DIR}/{self.card}.{self.key}.sock"

    def dial(self):
        c = socket.socket(socket.AF_UNIX)
        try:
            c.connect(self.path)
        except OSError:
            c.close()
            return False
        self.c = c
        return True

    def touch(self):
        """a question about this version waits in a queue: its resident, when there is one, counts its idle time from now"""
        if os.path.exists(self.path) and self.dial():
            self.c.close()

    def start(self):
        """connected to a resident of this version, a new one when there is none"""
        os.makedirs(DIR, exist_ok=True)
        if self.dial():
            os.utime(self.path)
            return
        env = dict(self.env)
        so = "" if MAC else shim()
        if not MAC:
            env.setdefault("KYOJIN_LOAD_NOCACHE", "0")                           # the next version reads the pack from the page cache
        if so:
            env["LD_PRELOAD"] = " ".join(x for x in (so, env.get("LD_PRELOAD")) if x)
        log = open(f"{DIR}/{self.card}.{self.key}.log", "w")
        p = subprocess.Popen([self.python, "-u", os.path.abspath(__file__), "--serve", self.path, *self.arg], cwd=self.tree, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        end = time.time() + 20
        while not self.dial():
            if p.poll() is not None or time.time() > end:
                raise RuntimeError(f"{self.name}: no resident, see {log.name}")
            time.sleep(0.05)

    def post(self, op, fds=(), **q):
        send(self.c, {"op": op, **q}, fds)

    def answer(self):
        r, fds = receive(self.c)
        if r is None:
            raise RuntimeError(f"{self.name}: the resident ended, see {self.path[:-5]}.log")
        if r.get("error"):
            raise RuntimeError(f"{self.name}: {r['error']}")
        return r, fds

    def ask(self, op, fds=(), **q):
        self.post(op, fds, **q)
        return self.answer()[0]


def together(vs, op):
    for v in vs:
        v.post(op)
    return [v.answer()[0] for v in vs]


def room(card, need, new=1, spare=()):
    """the residents used longest ago leave until `new` more have room; those of `spare` stay"""
    for f in glob.glob(DIR + "/*.*.*"):                                          # logs and kernel tables of yesterday
        if not f.endswith((".so", ".sock")) and time.time() - os.path.getmtime(f) > 86400:
            with contextlib.suppress(OSError):
                os.unlink(f)
    old = sorted(set(glob.glob(DIR + "/*.sock")) - set(spare), key=os.path.getmtime)
    here = sum(os.path.basename(s).startswith(card + ".") for s in spare if os.path.exists(s))
    while old and (low(need) or here + sum(os.path.basename(s).startswith(card + ".") for s in old) > KEEP - new):
        mine = [s for s in old if os.path.basename(s).startswith(card + ".")]
        s = (old if low(need) or not mine else mine)[0]
        old.remove(s)
        c = socket.socket(socket.AF_UNIX)
        try:
            c.settimeout(3)
            c.connect(s)
            send(c, {"op": "quit"})
            c.recv(1)                                                           # its end closes the socket
        except OSError:
            pass
        with contextlib.suppress(OSError):
            os.unlink(s)


def share(a, b):
    """b is on the card, a is not: a comes back on the pages of b wherever both hold the same weights. -> bytes shared"""
    pool, pair = {}, []
    for p, n, s in b.ask("weights")["w"]:
        pool.setdefault((n, s), []).append(p)
    for p, n, s in a.ask("weights")["w"]:
        if pool.get((n, s)):
            pair.append((p, pool[(n, s)].pop(), n, s))
    for i in range(0, len(pair), 200):
        q = pair[i:i + 200]
        b.post("export", p=[x[1] for x in q])
        fds = b.answer()[1]
        a.ask("pages", fds, p=[x[0] for x in q])
        for fd in fds:
            os.close(fd)
    for x, y, i, j in ((a, b, 0, 1), (b, a, 1, 0)):                             # and one host copy for both
        if pair:
            x.post("images", p=[q[i] for q in pair])
            r, fds = x.answer()
            y.ask("take", fds, p=[q[j] for q in pair], sum=[q[3] for q in pair], at=r["at"], files=r["files"])
            for fd in fds:
                os.close(fd)
    a.ask("in")
    return sum(q[2] for q in pair)


def ready(vs, say=print):
    """every version loaded, each alone on the card, then all of them on it. -> None, or the one that is there when they do not fit together"""
    if len(vs) == 1 and not os.path.exists(vs[0].path):
        room(vs[0].card, 1.7 * vs[0].size)
    for v in vs:
        v.start()
    new = [v for v in vs if not v.ask("hello")["loaded"]]
    for i, v in enumerate(new):
        t = time.time()
        r = v.ask("load", host=0 if len(vs) > 1 and i == len(new) - 1 else v.size * 23 // 20 >> 21 << 21)       # the last one finds the host copy of the weights at the other
        say(f"  {v.name}: loaded in {time.time() - t:.1f} s (pack {r['load_s']} s, prompts and captures {r['first_s']} s)")
        if i < len(new) - 1:
            say(f"  {v.name}: off the card in {v.ask('out')['s']} s")
    if len(vs) == 1:
        vs[0].ask("in")
        return None
    a, b = vs if new and new[-1] is vs[1] else vs[::-1]
    t = time.time()
    a.post("wake")
    b.ask("in")
    a.answer()
    try:
        n = share(a, b) if a.ask("hello")["pages"] and b.ask("hello")["pages"] else a.ask("in") and 0
        say(f"  both on the card, {n / 2 ** 30:.1f} GB of weights in one copy [{time.time() - t:.1f} s]")
        return None
    except RuntimeError as e:
        say(f"  they do not fit together ({str(e)[:120]}): one after the other")
        return b


def verdict(x, y):
    """x, y: the reads of two versions, pair by pair -> (median x, median y, % of y over x, +/- % at 99 %)"""
    d = [math.log(q / p) for p, q in zip(x, y)]
    m, n = st.median(d), len(d)
    if n < 4:
        return st.median(x), st.median(y), 100 * (math.exp(m) - 1), float("inf")
    e = sorted(d)                                                               # distribution-free interval of the median: the k-th smallest and largest
    k = next((k for k in range(n // 2, 0, -1) if sum(math.comb(n, i) for i in range(k)) * 2 / 2 ** n <= 0.01), 1)
    return st.median(x), st.median(y), 100 * (math.exp(m) - 1), 100 * max(e[-k] - m, m - e[k - 1])


def compare(a, b, rows, seconds=6.0, trace=False, say=print):
    """{rows: {old, new, pct, sure, reads: ([..], [..]), us: ({kernel: us}, ..)}}; sure = half width of the interval of pct at 99 %"""
    if a.key == b.key:                                                          # a version against itself: still two processes
        b.rename("copy")
    new = [v for v in (a, b) if not os.path.exists(v.path)]
    need = sum((1.1 if MAC else 1.7) * v.size for v in new)                      # on Linux: the pages of an integrated card, then their copy
    if new:
        room(a.card, need, len(new), {a.path, b.path})
    if new and low(need):
        say("  the memory of this machine does not hold both: one after the other, no interval")
        x, y = [alone(v, rows, say=say, leave=True) for v in (a, b)]
        return {R: {"old": x[R], "new": y[R], "pct": round(100 * (y[R] / x[R] - 1), 2), "sure": None, "reads": ([x[R]], [y[R]]), "note": [], "us": {}} for R in rows}
    there = ready([a, b], say)
    both, out = there is None, {}

    def turn(v):
        nonlocal there
        if there is not None and there is not v:
            there.ask("out")
            v.ask("in")
            there = v
    X = {R: ([], [], ["", ""], {}) for R in rows}
    size = {}

    def read(i, R, k=1):
        v = (a, b)[i]
        turn(v)
        for _ in range(k):
            if R not in size:                                                    # a read lasts about a tenth of a second
                size[R] = max(8, min(60, round(120 / st.median(v.ask("read", rows=R, n=8)["ms"]))))
            r = v.ask("read", rows=R, n=size[R])
            X[R][i].append(st.median(r["ms"]))
            X[R][2][i] = r["note"]
    if both:
        for R in rows:
            read(0, R), read(1, R)                                               # the first turn of each side is not counted
            X[R][0].clear(), X[R][1].clear()
            end, n = time.time() + seconds / len(rows), 0
            while time.time() < end or n < 8:
                for i in ((0, 1) if n % 2 == 0 else (1, 0)):
                    read(i, R)
                n += 1
    else:                                                                        # each change of side costs seconds: b a a b
        k = 10
        for side in (1, 0, 0, 1):
            for R in rows:
                read(side, R, k)
    if trace and not MAC:                                                        # a traced process cannot leave the card but by its end: only for a gap, and kept per version
        for R, (x, y, _, us) in X.items():
            _, _, pct, sure = verdict(x, y)
            for i, v in enumerate((a, b)):
                f = f"{v.path[:-5]}.{R}.us.json"
                if abs(pct) > max(1.0, sure if both else 0) and not os.path.exists(f):
                    turn(v)
                    with open(f, "w") as o:
                        json.dump(v.ask("trace", rows=R, n=4)["us"], o)
                if os.path.exists(f):
                    us[i] = json.load(open(f))
    if both:
        bad = [v.name for v in (a, b) if v.ask("check")["bad"]]
        if bad:
            raise RuntimeError(f"{bad}: a step wrote over the weights both versions share: this answer does not count, ask again")
    for R, (x, y, note, us) in X.items():
        old, new, pct, sure = verdict(x, y)
        out[R] = {"old": round(old, 3), "new": round(new, 3), "pct": round(pct, 2), "sure": round(sure, 2) if both and sure < 1e9 else None, "reads": (x, y), "note": note, "us": us}
    part((a, b), say)
    return out


def part(vs, say, leave=False):
    """the question is answered: off the card, kept for the next one or ended (KYOJIN_WARM_IDLE_S=0)"""
    if not leave and all(float(v.env.get("KYOJIN_WARM_IDLE_S", IDLE_S)) > 0 for v in vs):
        say(f"  off the card in {max(x['s'] for x in together(vs, 'out'))} s")
        return
    for v in vs:
        with contextlib.suppress(OSError):
            v.post("quit")
            v.c.recv(1)                                                         # its end closes the socket
        with contextlib.suppress(OSError):
            os.unlink(v.path)


def alone(v, rows, reads=12, say=print, leave=False):
    """{rows: median ms} of one version"""
    ready([v], say)
    out = {}
    for R in rows:
        v.ask("read", rows=R, n=8)
        out[R] = round(st.median(st.median(v.ask("read", rows=R, n=20)["ms"]) for _ in range(reads)), 3)
    part([v], lambda *_: None, leave)
    return out


def counts(rows):
    """"1,4,4x16" -> [1, 4, "4x16"]: users of a step, LxM = a verify pass of L users x M rows (step_time)"""
    return [int(x) if x.isdigit() else x for x in rows.split(",")]


def show(R, r, top=6):
    sure = f"+/- {r['sure']:.2f} % at 99 %, {len(r['reads'][0])} pairs" if r["sure"] is not None else "taken in turn on the card, no interval"
    users, _, m = str(R).partition("x")
    n = int(users) * int(m or 1)
    print(f"STEP {R} user(s): {r['old']:.3f} -> {r['new']:.3f} ms ({r['pct']:+.2f} %, {sure}), {n * 1000 / r['old']:.0f} -> {n * 1000 / r['new']:.0f} tok/s   {' '.join(sorted(set(r['note'])))}", flush=True)
    if len(r["us"]) == 2:
        u, v = r["us"][0], r["us"][1]
        for k in sorted(set(u) | set(v), key=lambda k: -abs(v.get(k, 0) - u.get(k, 0)))[:top]:
            if abs(v.get(k, 0) - u.get(k, 0)) > 5:
                print(f"     {v.get(k, 0) - u.get(k, 0):+8.1f} us  {u.get(k, 0):8.1f} -> {v.get(k, 0):8.1f}  {k.split('(')[0][:70]}")


def main():
    with contextlib.suppress(Exception):
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, resource.getrlimit(resource.RLIMIT_NOFILE)[1]),) * 2)
    if sys.argv[1:2] == ["--serve"]:
        path, pack, rows, ctx, text = sys.argv[2:7]
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        faulthandler.enable()
        with contextlib.suppress(Exception):
            ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)     # the helper that checkpoints this process is its child, not its parent
        sys.path.insert(0, os.environ["BD_SRC"])
        Resident(argparse.Namespace(pack=pack, rows=counts(rows), ctx=int(ctx), text=text)).serve(path)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    A = ap.add_argument
    A("pack")
    A("trees", nargs="+")
    A("--rows", default="1")
    A("--ctx", type=int, default=1024)
    A("--seconds", type=float, default=6.0)
    A("--json", default="", help="every read, to this file")
    A("--trace", action="store_true", help="CUDA: the kernels whose time moved")
    a = ap.parse_args()
    rows = counts(a.rows)
    vs = [Version(n, t, os.path.abspath(os.path.expanduser(a.pack)), rows, a.ctx) for n, t in zip(("old", "new"), a.trees)]
    if len(vs) == 1:
        print(json.dumps(alone(vs[0], rows)))
        return
    res = compare(*vs, rows, a.seconds, a.trace)
    for R, r in res.items():
        show(R, r)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
