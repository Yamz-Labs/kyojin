"""vha_postmix keeps its folded matrix per weight OBJECT: a new weight at a freed weight's address never gets the old matrix."""
import pytest

torch = pytest.importorskip("torch")

from kyojin_core.backends.torch_fastops import TorchFastOps  # noqa: E402
from kyojin_core.backends.torch_fuse import TorchFuse  # noqa: E402
from kyojin_core.backends.torch_ref import TorchRef  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class Fast(TorchFuse, TorchFastOps, TorchRef):
    pass


@pytest.mark.parametrize("inference", [False, True])
def test_new_weights_get_a_new_matrix(inference):
    be = Fast(DEV)
    with torch.inference_mode(inference):
        for seed in range(12):
            g = torch.Generator(device=DEV).manual_seed(seed)
            o = torch.randn(3, 64 * 32, device=DEV, generator=g).half()
            U, V = (torch.randn(64, 4, device=DEV, generator=g) * 0.3 for _ in range(2))
            want = torch.einsum("hg,tgd->thd", torch.eye(64, device=DEV) + V @ U.T, o.view(3, 64, 32).float()).reshape(3, -1)
            for _ in range(2):
                assert (be.vha_postmix(o, n_head=64, U=U, V=V).float() - want).abs().max() < 2e-2
            del o, U, V
