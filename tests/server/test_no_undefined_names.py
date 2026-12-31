"""No undefined name in the serving / graph / vision / spec modules (pyflakes): a moved helper that drops an import or a constant
(d5c9d85a dropped sampled_spec / verify_pick_device / PREFILL_CHUNK / MIN_SLICE from batch_engine) fails here, not at the first
--slots > 1 request."""
import os

import pytest

pyflakes_api = pytest.importorskip("pyflakes.api")
from pyflakes import reporter as _rep  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "kyojin_core")
DIRS = ("server", "graph", "vision", "spec")


def test_no_undefined_names():
    bad = []

    class R(_rep.Reporter):
        def __init__(self):
            pass

        def flake(self, message):
            if type(message).__name__ in ("UndefinedName", "UndefinedExport", "UndefinedLocal"):
                bad.append(str(message))

        def syntaxError(self, filename, msg, lineno, offset, text):
            bad.append(f"{filename}:{lineno}: {msg}")

        def unexpectedError(self, filename, msg):
            bad.append(f"{filename}: {msg}")

    for d in DIRS:
        for dp, _, fs in os.walk(os.path.join(ROOT, d)):
            for f in fs:
                if f.endswith(".py"):
                    pyflakes_api.checkPath(os.path.join(dp, f), R())
    assert not bad, "\n".join(bad)
