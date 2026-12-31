"""A pack that ties its output head to the embedding (no head.weight tensor) still gets its MTP head: the head reads embed.weight,
as the trunk graph does (graph/builders head_w); a pack with both keeps its own head.weight."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402
from kyojin_core.spec.heads import mtp_gqa as QM  # noqa: E402
from tests.spec.test_mtp_head_packed_kv import CFG, weights  # noqa: E402


def test_tied_pack_head_reads_the_embedding():
    full = weights()
    tied = lambda n: None if n == "head.weight" else full(n)  # noqa: E731
    with pytest.raises(KeyError, match="missing weights"):
        QM.PackMTPHead(TorchRef("cpu"), lambda n: None if n == "mtp.fc.weight" else full(n), CFG)
    h = QM.PackMTPHead(TorchRef("cpu"), QM._tied_head(tied), CFG)
    assert h.w["head"] is full("embed.weight")


def test_untied_pack_keeps_its_head():
    full = weights()
    h = QM.PackMTPHead(TorchRef("cpu"), QM._tied_head(full), CFG)
    assert h.w["head"] is full("head.weight") and h.w["embed"] is full("embed.weight")
