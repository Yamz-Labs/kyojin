"""KYOJIN_TRAINED_FP8 asks for the stored FP8 products by itself on a torch-family card (no KYOJIN_STORED_ROWS), and for nothing else."""
import types

import pytest

pytest.importorskip("torch")

from kyojin_core.backends import foreign_quant_kernels as FQ  # noqa: E402
from kyojin_core.backends import fp4_rows as F  # noqa: E402
from kyojin_core.backends import torch_serve as TS  # noqa: E402
from kyojin_core.weights import pack_descriptor as PD  # noqa: E402
from kyojin_core.weights.formats import FP8_STORED_FORMATS  # noqa: E402


def test_trained_fp8_alone_names_its_linears(monkeypatch):
    monkeypatch.delenv("KYOJIN_STORED_ROWS", raising=False)
    monkeypatch.setattr(FQ, "fq_available", lambda: True)
    monkeypatch.setattr(PD, "linear_weight_names", lambda nodes: ({"w", "x"}, set(), {"x"}))
    seen = []
    monkeypatch.setattr(F, "loadable", lambda fmts, stored, dev, asked=False: (seen.append(asked), tuple(fmts) if asked else ())[1])
    graph, be = types.SimpleNamespace(nodes=()), types.SimpleNamespace(raw_dense_fmts=tuple(FP8_STORED_FORMATS))
    monkeypatch.delenv("KYOJIN_TRAINED_FP8", raising=False)
    assert TS.stored_linears(graph, be, "cuda") == {} and not any(seen)
    monkeypatch.setenv("KYOJIN_TRAINED_FP8", "1")
    assert TS.stored_linears(graph, be, "cuda") == {"trained_fp8": {"w"}}
