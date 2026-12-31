"""Verify kyojin_core/server/ has zero direct imports of backend frameworks."""
import ast
from pathlib import Path

FORBIDDEN = ("torch", "mlx", "triton", "pycuda", "cupy", "Metal")
SERVER_DIR = Path(__file__).resolve().parents[2] / "kyojin_core" / "server"


def _is_forbidden(name: str) -> bool:
    return any(name == b or name.startswith(b + ".") for b in FORBIDDEN)


def test_server_zero_bound_imports():
    offenders = []
    for path in sorted(SERVER_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_forbidden(alias.name):
                        offenders.append(f"{path.relative_to(SERVER_DIR)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if _is_forbidden(mod):
                    offenders.append(f"{path.relative_to(SERVER_DIR)}:{node.lineno}: from {mod} import ...")
    assert not offenders, "Backend-bound imports found in kyojin_core/server/:\n" + "\n".join(offenders)
