"""mla_moe aliases with no MLX weight table are refused by name when the MLX stepper is built (not a KeyError in the middle of a load)."""
import pytest

from kyojin_core.graph.builders.mla_moe import MLX_UNSUPPORTED
from kyojin_core.weights.names import family_for
from kyojin_core.server import mlx_engine as ME
from kyojin_core.server import mlx_meta


@pytest.mark.parametrize("mt", MLX_UNSUPPORTED)
def test_mla_moe_aliases_refused_on_mlx(mt):
    assert family_for(mt) is None                       # still true: the day a table lands, drop the alias from MLX_UNSUPPORTED
    with pytest.raises(ValueError, match=f"{mt}.*unsupported on MLX"):
        ME.generic_stepper_factory("/nonexistent", {"model_type": mt}, 64, 16)


def test_served_types_not_refused():
    for mt in ("glm4_moe_lite", "deepseek2"):
        assert mt not in MLX_UNSUPPORTED and family_for(mt) is not None
