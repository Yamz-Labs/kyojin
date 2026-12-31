"""In-graph greedy sampler: GraphDecode(pick=argmax_pick) puts the argmax in the captured step, so tokens are outputs of the replay
(one host read per step) and capture failure falls back to the same eager rule. CUDA only."""
import types

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA graph capture needs a GPU", allow_module_level=True)

from kyojin_core.backends.cuda.graph_decode import GraphDecode, argmax_pick


class _Ex:
    def __init__(self):
        self.be = types.SimpleNamespace(dev="cuda")
        self.state = {}
        self.g = None

    def run(self, tokens, pos, head_rows="last", **kw):
        r = tokens.shape[0]
        lg = torch.nn.functional.one_hot(tokens.long() % 8, 8).to(torch.float32) * 10.0
        return {"logits": lg}


def test_argmax_pick_is_device_only():
    x = torch.tensor([[1.0, 5.0, 2.0], [9.0, 0.0, 1.0]], device="cuda")
    assert argmax_pick(x).tolist() == [1, 0]


def test_graph_decode_pick_captures_sampler_rows1_and_verify():
    ex = _Ex()
    g = GraphDecode(ex, warmups=1, pick=argmax_pick)
    for tok, p in [(3, 0), (5, 1), (2, 2), (7, 3)]:
        tt = g.step_tokens(tok, p)
        assert tt.shape == (1,) and tt.dtype == torch.long
        assert int(tt.reshape(-1)[0]) == tok % 8
    assert g.n_capture == 1 and g.n_replay >= 1
    # rows > 1 (spec verify): one device argmax per row, captured in the same graph
    gv = GraphDecode(ex, warmups=1, rows=4, pick=argmax_pick)
    toks = torch.tensor([1, 4, 6, 0], dtype=torch.long, device="cuda")
    for _ in range(3):
        tt = gv.step_tokens(toks, 8)
        assert tt.tolist() == [1, 4, 6, 0]
    assert gv.n_capture == 1 and gv.n_replay >= 1
    # no sampler -> explicit error rather than reading missing output
    g0 = GraphDecode(ex, warmups=1)
    with pytest.raises(RuntimeError):
        g0.step_tokens(3, 0)
