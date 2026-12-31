"""Every `D.<name>` / `IS.<name>` the MLA-DSA backend reads from its indexer modules must exist there
(a missing SESS_MAX broke every >= 2-lane indexer batch with an AttributeError after the first token)."""
import re
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")


def test_indexer_module_attrs_exist():
    from kyojin_core.ext.mlx import idx_score, idx_topk
    src = Path(__file__).resolve().parents[2].joinpath("kyojin_core/backends/mlx_mla_dsa.py").read_text()
    for alias, mod in (("D", idx_topk), ("IS", idx_score)):
        names = set(re.findall(rf"(?<![\w.]){alias}\.([A-Za-z_]\w*)", src))
        missing = sorted(n for n in names if not hasattr(mod, n))
        assert not missing, f"{alias} ({mod.__name__}) lacks {missing}"
