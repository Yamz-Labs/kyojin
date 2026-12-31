"""Primitive count of ONE attn_mla_dsa decode node per compress ratio (mx.export_to_dot of the lazy graph, inputs evaluated first). usage: python tools/ds41_attn_ops.py MODEL_DIR [CTX]"""
import collections, io, os, re, sys
import mlx.core as mx
from kyojin_core.engine import state_kinds  # noqa
from kyojin_core.backends.mlx import MLXBackend
from kyojin_core.server.mlx_engine import stepper_builder
from kyojin_core.server.mlx_meta import load_meta
MODEL, CTX = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1024
meta = load_meta(MODEL)
fac, _ = stepper_builder(str(meta.cfg.get("model_type")))
s = fac(meta.path, meta.cfg, cap=CTX + 512, chunk=min(CTX, 1024))()
s.prefill(list(range(1000, 1000 + CTX)))
orig = MLXBackend.attn_mla_dsa
seen = {}


def wrapped(self, x, pos, *a, **k):
    r = k.get("ratio")
    if r in seen:
        return orig(self, x, pos, *a, **k)
    mx.eval(x)
    out = orig(self, x, pos, *a, **k)
    f = io.StringIO()
    mx.export_to_dot(f, out)
    names = re.findall(r'\[label ="([^"]*)"', f.getvalue())
    prims = names
    seen[r] = collections.Counter(prims)
    return out


MLXBackend.attn_mla_dsa = wrapped
o = s.step([1234], return_argmax=True)
mx.eval(o[0] if isinstance(o, tuple) else o)
for r, c in seen.items():
    print(f"OPS ratio {r}: total {sum(c.values())}", dict(c.most_common()), flush=True)
