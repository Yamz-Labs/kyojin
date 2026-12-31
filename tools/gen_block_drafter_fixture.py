"""Reference outputs of the MLX block drafter (spec/heads/block_drafter) on the tiny numpy packs of tests/spec/block_pack.py, for the
torch twin's cross-backend parity test (tests/spec/test_torch_block_drafter.py). Run on a Mac with mlx:
  python tools/gen_block_drafter_fixture.py   -> tests/fixtures/block_drafter_mlx_ref.npz
Per scenario and feed round k: logits_<name>_<k> [rows, V] fp32 and toks_<name>_<k> (the drafted block, all rows)."""
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402

from tests.spec import block_pack as BP  # noqa: E402
from kyojin_core.spec.heads.block_drafter import BlockDraftHead  # noqa: E402

mx.set_default_device(mx.cpu)


def _target(table, head):
    g = types.SimpleNamespace(nodes=[types.SimpleNamespace(block="embed", weights={"table": "T"}, params={}, outs=("x0",)),
                                     *[types.SimpleNamespace(block="layer", weights={}, outs=(f"l{i}.out",)) for i in range(5)],
                                     types.SimpleNamespace(block="lm_head", weights={"weight": "H"}, params={}, outs=("logits",))])
    be = types.SimpleNamespace(embed=lambda ids, table, **_: table[ids], lm_head=lambda h, weight, **_: h @ weight.T)
    return g, be, {"T": mx.array(table), "H": mx.array(head)}.__getitem__


out = {}
for name, (mk, window, _) in BP.SCENARIOS.items():
    with tempfile.TemporaryDirectory() as d:
        tw = mk(Path(d), window)
        table, head = tw if tw is not None else (np.zeros((BP.V, BP.D), np.float32), np.zeros((BP.V, BP.D), np.float32))
        g, be, W = _target(table, head)
        h = BlockDraftHead("mlx", d, g, be, W, cap=256, log=lambda *a: None)
        st, n = h.new_state(), 0
        for k, (ctx, anchor) in enumerate(BP.contexts(name)):
            h.observe(st, mx.array(ctx), n)
            n += ctx.shape[0]
            lg = h.block_logits(st, anchor, n)[0]
            out[f"logits_{name}_{k}"] = np.array(lg)
            out[f"toks_{name}_{k}"] = np.array(h.draft(st, anchor, n, h.max_draft), dtype=np.int64)
dst = ROOT / "tests" / "fixtures" / "block_drafter_mlx_ref.npz"
dst.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(dst, **out)
print(f"wrote {dst} ({dst.stat().st_size} bytes, {len(out)} arrays)")
