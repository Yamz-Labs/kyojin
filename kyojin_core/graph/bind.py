"""Weight binding check: native checkpoint names (HF safetensors index / GGUF tensor list) -> logical (canonical) names via the B3b name tables,
EXL3 quantised groups (`<mod>.trellis|suh|svh|mul1|mcg|...`) collapse to the logical `<mod>.weight`. A graph is BOUND when every weight name it reads is in that set."""
from __future__ import annotations

import re
from typing import Iterable, List, Set

from ..weights.names import load_table

QSUFFIX = ("trellis", "suh", "svh", "mul1", "mcg")


def logical_names(native: Iterable[str], family: str, kind: str = "hf", table_dir=None) -> Set[str]:
    t = load_table(family, table_dir)
    out, seen = set(), set()
    for n in native:
        head, _, tail = n.rpartition(".")
        if tail in QSUFFIX:                         # EXL3 quantised linear: one logical weight per module
            n = head + ".weight"
        if n in seen:
            continue
        seen.add(n)
        c = t.map(kind, n)
        if c is not None:
            c = re.sub(r"\.experts\.\d+\.", ".experts.", c)          # per-expert tensors -> one stacked logical weight
        if c is not None:
            out.add(c)
    return out


def unbound(graph, logical: Set[str]) -> List[str]:
    return sorted(w for w in graph.weight_names() if w not in logical)
