# SPDX-License-Identifier: MIT
"""A pass that reads prompt rows (run_batch reads=True) hands 16 bits from block to block when its embedding does, over an fp32 residual; decode and verify
rounds (reads=False) keep what the blocks return."""
from types import SimpleNamespace as NS

import pytest

torch = pytest.importorskip("torch")
from kyojin_core import arrays  # noqa: E402
from kyojin_core.graph.batch import run_batch  # noqa: E402
from kyojin_core.graph.program import Program  # noqa: E402

D = 4


class Be:
    """blocks that compute in fp32 and note the dtype they were fed"""

    def __init__(self):
        self.fed = {}

    def _note(self, name, *xs):
        self.fed[name] = tuple(x.dtype for x in xs)
        return [x.float() for x in xs]

    def embed(self, tokens, **k):
        return (torch.nn.functional.one_hot(tokens % D, D) + 1).half()

    def rmsnorm(self, x, **k):
        x, = self._note("rmsnorm", x)
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True))

    def dense_mlp(self, x, **k):
        return self._note("dense_mlp", x)[0] * 3

    def add(self, a, b, **k):
        a, b = self._note("add", a, b)
        return a + b

    def lm_head(self, h, **k):
        return self._note("lm_head", h)[0]


def _run(**kw):
    node = lambda i, block, ins, out: NS(id=i, block=block, params={}, weights={}, ins=ins, outs=[out], state=None)
    nodes = [node("e", "embed", ["tokens"], "h"), node("n", "rmsnorm", ["h"], "x"), node("m", "dense_mlp", ["x"], "y"), node("a", "add", ["h", "y"], "r"),
             node("head", "lm_head", ["r"], "logits")]
    g, be = NS(nodes=nodes, outputs=("logits",)), Be()
    execs = [NS(g=g, be=be, w=lambda name: None, state={}, _prog=Program(g, nodes), _rms_out16=lambda: False) for _ in range(2)]
    out = run_batch(execs, tokens=torch.arange(6), pos=torch.arange(6), **kw)["logits"]
    return be.fed, out


@pytest.mark.parametrize("rows", [{"seg_lens": [1, 5]}, {"rows": 3}])
def test_a_pass_with_prompt_rows_hands_16_bits_on(rows):
    if not arrays.of(torch.zeros(1, dtype=torch.float16)).is_fp16(torch.zeros(1, dtype=torch.float16)):
        pytest.skip("this backend has no 16-bit stream")
    half, wide = torch.float16, torch.float32
    fed, out = _run(**rows, reads=True)
    assert fed == {"rmsnorm": (half,), "dense_mlp": (half,), "add": (wide, half), "lm_head": (wide,)}
    before, exact = _run(**rows)
    assert before == {"rmsnorm": (half,), "dense_mlp": (wide,), "add": (half, wide), "lm_head": (wide,)}
    assert torch.allclose(out, exact, rtol=2e-3)
