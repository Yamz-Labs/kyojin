# SPDX-License-Identifier: MIT
"""The plain copies a test makes (x.cuda(), x.cpu(), x.to(device)) go through backends/host_copy on a card whose runtime can lose a part of them, so
that several suites at once on one card compare right values. Other cards, small copies and pinned memory: torch's own methods, untouched."""
import sys

import pytest


def route(T, staged):
    """the copy methods of the tensor class T, `staged(x, dev)` first; -> the ones they replace"""
    old = {k: getattr(T, k) for k in ("cuda", "cpu", "to")}

    def cuda(self, *a, **k):
        y = None if a or k or self.requires_grad else staged(self, "cuda")
        return old["cuda"](self, *a, **k) if y is None else y

    def cpu(self, *a, **k):
        y = None if a or k or self.requires_grad else staged(self, "cpu")
        return old["cpu"](self, *a, **k) if y is None else y

    def to(self, *a, **k):
        plain = len(a) == 1 and not k and (isinstance(a[0], str) or type(a[0]).__name__ == "device") and not self.requires_grad
        y = staged(self, a[0]) if plain else None
        return old["to"](self, *a, **k) if y is None else y
    T.cuda, T.cpu, T.to = cuda, cpu, to
    return old


@pytest.fixture(scope="session", autouse=True)
def _exact_card_copies():
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        yield
        return
    from kyojin_core.backends import host_copy
    if not host_copy.lossy("cuda"):
        yield
        return
    old = route(torch.Tensor, host_copy.staged)
    yield
    for k, f in old.items():
        setattr(torch.Tensor, k, f)
