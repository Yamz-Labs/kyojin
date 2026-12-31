"""Peak-memory test: the embedding table is cached in its stored dtype, not as an fp32 shadow (cuda-glm-qwen backend, CPU device), and the output is identical."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")


class FakeTensor:
    def __init__(self, name, fmt, arr):
        self.name, self.fmt, self.shape, self._a = name, fmt, arr.shape, arr

    def view(self):
        return self._a.view(np.uint8)


def _backend():
    try:
        from tools.head_kl_gate import _backend as make
        return make("cpu")
    except Exception as e:                                                  # no cuda backend stack in this tree
        pytest.skip(f"cuda-glm-qwen backend unavailable: {e}")


def _cached_bytes(be):
    return sum(v.numel() * v.element_size() for v in be._w.values() if torch.is_tensor(v))


@pytest.mark.parametrize("fmt,dt", [("f16", np.float16), ("f32", np.float32)])
def test_embed_keeps_stored_dtype(fmt, dt, monkeypatch):
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((512, 64)).astype(dt)
    t = FakeTensor("embed.weight", fmt, arr)
    toks = torch.tensor([3, 7, 511, 0, 7])
    be = _backend()
    got = be.embed(toks, norm_eps=0.0, table=t)
    assert _cached_bytes(be) == arr.nbytes                                   # one copy, stored size
    assert got.dtype == torch.float32 and torch.equal(got, torch.as_tensor(arr[toks.numpy()].astype(np.float32)))   # exact: widening of the same rows
    for _ in range(50):                                                      # decode steps do not grow the cache
        be.embed(toks, norm_eps=0.0, table=t)
    assert _cached_bytes(be) == arr.nbytes


def test_census_flags_shadow_copy():
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
    from tools.mem_census import census
    arr = np.ones((128, 32), np.float16)
    t = FakeTensor("embed.weight", "f16", arr)
    be = _backend()
    be.Wraw(t)
    assert census(be)["dup_bytes"] == 0
    be.W(t)                                                                  # an fp32 shadow of the same name
    c = census(be)
    assert c["dup_bytes"] == arr.nbytes and "embed.weight" in c["dups"]
