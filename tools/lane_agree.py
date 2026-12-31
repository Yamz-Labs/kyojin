"""batch_step token/logit agreement: usage: python tools/lane_agree.py MODEL N STEPS OUT.npy ; run with and without a knob, compare with tools/lane_agree.py --cmp A B"""
import os, sys
import numpy as np
if sys.argv[1] == "--cmp":
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3]); print("top1 agree", (a["ids"] == b["ids"]).mean(), "max|dlogit|", np.abs(a["lg"] - b["lg"]).max()); sys.exit()
import mlx.core as mx
from kyojin_core.engine import state_kinds  # noqa
from kyojin_core import device
device.install("mlx")
from kyojin_core.backends import mlx_batch_decode as BD
from kyojin_core.server.mlx_engine import stepper_builder
from kyojin_core.server.mlx_meta import load_meta
meta = load_meta(sys.argv[1]); N = int(sys.argv[2]); STEPS = int(sys.argv[3])
fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
s0 = fac(meta.path, meta.cfg, cap=2048, chunk=512)()
lanes = [s0] + [s0.rebuild() for _ in range(N - 1)]
for i, l in enumerate(lanes):
    l.drafter, l.spec_depth, l.aux = None, 0, ()
    l.prefill([1000 + 37 * i + 5 * j for j in range(300 + 130 * i)])
mx.synchronize()
toks = [1234 + i for i in range(N)]; ids = []; lg_all = []
for _ in range(STEPS):
    am, lg = BD.batch_step(lanes, toks); mx.synchronize()
    toks = [int(x) for x in am.tolist()]; ids.append(toks); lg_all.append(np.array(lg.astype(mx.float32)))
np.savez(sys.argv[4], ids=np.array(ids), lg=np.stack(lg_all))
