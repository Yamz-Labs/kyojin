"""The ablation projection y - w R^T (R y): one portable core (ext/csrc portable_project_out_core) on Metal, cuda and hip, checked against the maths."""
import numpy as np
import pytest

SHAPES = [(1, 4096, 1), (8, 7168, 3), (3, 4097, 32), (257, 512, 3)]


def _ref(y, R, w):
    return y - w * ((y @ R.T) @ R)


def _data(T, D, K):
    rng = np.random.default_rng(D + K)
    return 3 * rng.standard_normal((T, D)).astype(np.float32), np.linalg.qr(rng.standard_normal((D, K)))[0].T.astype(np.float32)


@pytest.mark.parametrize("T,D,K", SHAPES)
def test_metal(T, D, K):
    mx = pytest.importorskip("mlx.core")
    from kyojin_core.ext.mlx.gpu_port_glue import project_out

    if not mx.metal.is_available():
        pytest.skip("no Metal")
    y, R = _data(T, D, K)
    for dt, tol in ((mx.float32, 1e-3), (mx.bfloat16, 2e-2), (mx.float16, 2e-2)):
        ym = mx.array(y).astype(dt)
        out = project_out(ym, mx.array(R), 3.5)
        want = _ref(np.array(ym.astype(mx.float32)), R, 3.5)
        assert out.dtype == dt and np.abs(np.array(out.astype(mx.float32)) - want).max() <= tol * np.abs(want).max()


@pytest.mark.parametrize("T,D,K", SHAPES)
def test_cuda_hip(T, D, K):
    torch = pytest.importorskip("torch")
    from kyojin_core.ext.portable_glue import try_portable_project_out

    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    y, R = _data(T, D, K)
    for dt, tol in ((torch.float32, 1e-3), (torch.bfloat16, 2e-2), (torch.float16, 2e-2)):
        yt = torch.from_numpy(y).to("cuda", dt)
        out = try_portable_project_out(yt, torch.from_numpy(R).cuda(), 3.5)
        if out is None:
            pytest.skip("the built ext has no portable_project_out")
        want = _ref(yt.float(), torch.from_numpy(R).cuda(), 3.5)
        assert out.dtype == dt and float((out.float() - want).abs().max()) <= tol * float(want.abs().max())
