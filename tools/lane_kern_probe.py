"""Per-kernel GPU ms of batch_step at N1 vs N2 lanes (1 dispatch per command buffer => exact), via libcbcount; prints kernels by delta.
usage: MLX_MAX_OPS_PER_BUFFER=1 python tools/lane_kern_probe.py MODEL N1,N2 [CAP]"""
import re, collections, ctypes, os, sys
os.environ.setdefault("MLX_MAX_OPS_PER_BUFFER", "1")
import mlx.core as mx
from kyojin_core.engine import state_kinds  # noqa
from kyojin_core import device
device.install("mlx")
from kyojin_core.backends import mlx_batch_decode as BD
from kyojin_core.server.mlx_engine import stepper_builder
from kyojin_core.server.mlx_meta import load_meta
LIB = os.path.expanduser("~/work/kyo_mac/v1_mac/tools/cbcount/libcbcount.dylib")
L = ctypes.CDLL(LIB)
L.cb_commits.restype = ctypes.c_long; L.cb_ndisp.restype = ctypes.c_long; L.cb_ndisp.argtypes = [ctypes.c_long]
L.cb_times.argtypes = [ctypes.c_long, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
L.cb_disp.argtypes = [ctypes.c_long, ctypes.c_int]; L.cb_kname.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
L.cb_install(); L.cb_rec(1)
MODEL = sys.argv[1]; NS = [int(x) for x in sys.argv[2].split(",")]
meta = load_meta(MODEL)
fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
s0 = fac(meta.path, meta.cfg, cap=int(os.environ.get("CAP", "2048")), chunk=512)()
lanes = [s0]
names = {}
def kn(i):
    if i not in names:
        b = ctypes.create_string_buffer(256); L.cb_kname(i, b, 256); names[i] = b.value.decode()
    return names[i]
res = []
for N in NS:
    while len(lanes) < N:
        lanes.append(s0.rebuild())
    Ls = lanes[:N]
    for i, l in enumerate(Ls):
        l.drafter, l.spec_depth, l.aux = None, 0, ()
        if l.n < 64:
            l.prefill([1000 + 7 * i + j for j in range(64)])
    mx.synchronize()
    toks = [1234] * N
    def one():
        global toks
        am, lg = BD.batch_step(Ls, toks); mx.synchronize(); toks = [int(x) for x in am.tolist()]
    for _ in range(4): one()
    R = 4; acc = collections.defaultdict(lambda: [0.0, 0.0]); tot = 0.0
    for _ in range(R):
        c0 = L.cb_commits(); one(); c1 = L.cb_commits()
        a, b = ctypes.c_double(), ctypes.c_double()
        for q in range(c0, c1):
            L.cb_times(q, ctypes.byref(a), ctypes.byref(b)); n = L.cb_ndisp(q)
            if n < 1 or b.value <= a.value or b.value - a.value > 1: continue
            ms = (b.value - a.value) * 1e3; tot += ms
            for i in range(n):
                k = re.sub(r'_m[1-9](?=_)|_vec__\d_\d|(?<=_)(?:5_[1-9])(?=_)', '_mN', kn(L.cb_disp(q, i))); acc[k][0] += ms / n / R; acc[k][1] += 1.0 / R
    res.append((N, acc, tot / R))
    print(f"N={N}: gpu {tot/R:.1f} ms/step (1 dispatch/buffer)", flush=True)
A, B = res[0][1], res[-1][1]
rows = sorted(((B.get(k, [0, 0])[0] - A.get(k, [0, 0])[0], k) for k in set(A) | set(B)), reverse=True)
print("delta_ms ms@N1 ms@N2 n1 n2 kernel")
for d, k in rows[:18]:
    a = A.get(k, [0, 0]); b = B.get(k, [0, 0])
    print(f"{d:6.2f} {a[0]:6.2f} {b[0]:6.2f} {a[1]:5.0f} {b[1]:5.0f} {k[:200]}")
