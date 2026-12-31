"""Mac micro-bench: 81 chained hc_gated_mix calls (T=1) with synthetic Qwen4-like shapes, lazy graph, eager vs mx.compile."""
import sys, time, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mlx.core as mx
from kyojin_core.backends.mlx_hc_qsa_ple import HcQsaPleBlocks
class B(HcQsaPleBlocks):
    def linear(self, x, *, weight): return x @ weight.T
n, D, R, L = 4, 2048, 256, 81
b = B()
ws = [dict(norm=(mx.random.normal((n*D,))*0.1).astype(mx.bfloat16), down=(mx.random.normal((R, n*D))*0.02).astype(mx.bfloat16),
           up=(mx.random.normal((n*D, R))*0.02).astype(mx.bfloat16), inject=(mx.random.normal((n, n*D))*0.02).astype(mx.bfloat16)) for _ in range(L)]
mx.eval(ws)
x0 = mx.random.normal((1, n, D)).astype(mx.bfloat16)
def run(x):
    for w in ws:
        m, inj = b.hc_gated_mix(x, hc=n, eps=1e-6, use_combine=True, **w)
        x = x + m[:, None, :] * inj[:, :, None]
    return x
for name, f in (("eager", run), ("compile", mx.compile(run))):
    for _ in range(3): mx.eval(f(x0))
    t = time.perf_counter()
    for _ in range(10): mx.eval(f(x0))
    print(name, f"{(time.perf_counter()-t)/10*1e3:.2f} ms / {L} calls")
