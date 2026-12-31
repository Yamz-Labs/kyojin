"""kda_triton.gdn_gates_proj_ok on stand-in tensors (CPU): the one-launch gates take up to 16 rows, on CUDA only. The predicate and its row cap are read from
the module's source, so no triton and no GPU are needed."""
import ast
import types
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "kyojin_core" / "backends" / "kda_triton.py"
H, D = 32, 2048


class Rows:
    """what the predicate reads of a device tensor"""
    is_cuda, dtype, device = True, "fp16", "cuda:0"

    def __init__(self, *shape):
        self.shape = shape

    def dim(self):
        return len(self.shape)

    def stride(self, i):
        return 1

    def is_contiguous(self):
        return True

    def numel(self):
        return self.shape[0]


def _predicate(hip):
    body = [n for n in ast.parse(SOURCE.read_text()).body
            if (isinstance(n, ast.FunctionDef) and n.name == "gdn_gates_proj_ok") or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "GATES_PROJ_ROWS")]
    assert len(body) == 2
    torch = types.SimpleNamespace(version=types.SimpleNamespace(hip=hip), float32="fp32", float16="fp16", bfloat16="bf16", is_tensor=lambda x: isinstance(x, Rows))
    scope = {"torch": torch}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SOURCE), "exec"), scope)
    return scope["gdn_gates_proj_ok"]


@pytest.mark.parametrize("T,cuda", [(1, True), (9, True), (16, True), (17, False)])
def test_rows_of_one_launch(T, cuda):
    w = Rows(H, D)
    assert _predicate(None)(Rows(T, D), w, w, Rows(H), Rows(H)) is cuda
    assert _predicate("7.1")(Rows(T, D), w, w, Rows(H), Rows(H)) is False          # ROCm stays on the two-step path
