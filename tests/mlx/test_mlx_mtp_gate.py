"""mtp_head.mtp_layer_head: the GGUF nextn MTP head binds when the trunk's model_type registers an MTP layer builder and the pack has the
nextn input tensors; a config of the same layout whose model_type registers none (deepseek2) never binds, and says why."""
import json
import os

import pytest

pytest.importorskip("mlx.core")

from kyojin_core.spec.heads.mtp_meta import mtp_layer_idx, nextn_layer  # noqa: E402
from kyojin_core.spec.heads.mtp_head import mtp_layer_head  # noqa: E402
from kyojin_core.graph.config import from_gguf_meta  # noqa: E402

HERE = os.path.join(os.path.dirname(__file__), "..", "graph")
HY = from_gguf_meta(json.load(open(os.path.join(HERE, "hy4_flash_meta.json"))))
NEXTN = {f"blk.42.nextn.{r}.weight" for r in ("eh_proj", "enorm", "hnorm", "shared_head_norm")}


def test_nextn_head_binds_on_a_registered_mtp_builder():
    assert mtp_layer_idx(HY) == 42 and nextn_layer(HY, NEXTN.__contains__) == 42


def test_nextn_head_needs_the_pack_tensors():
    assert nextn_layer(HY, (NEXTN - {"blk.42.nextn.hnorm.weight"}).__contains__) is None
    assert mtp_layer_idx({**HY, "nextn_predict_layers": 0}) is None


def test_no_nextn_head_without_a_registered_mtp_builder():
    with pytest.raises(KeyError, match="no MTP layer graph"):
        mtp_layer_head("mlx", {**HY, "model_type": "deepseek2"}, None, lambda n: n if n in NEXTN else None)
