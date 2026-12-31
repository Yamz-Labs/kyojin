import numpy as np

from kyojin_core.kv import window_policy as WP


def test_first_key_and_mask_agree_with_the_naive_definition():
    for off, T, W in ((0, 5, 4), (10, 7, 4), (100, 64, 32), (3, 3, 0)):
        qp = (off + np.arange(T))[:, None]
        kp = np.arange(off + T)[None, :]
        vis = WP.visible(qp, kp, W)
        lo = WP.first_key(off, T, W)
        assert not vis[:, :lo].any()                      # nothing left of first_key is ever visible
        assert vis[:, lo:].any(axis=1).all()              # every row sees something
        want = (kp <= qp) & ((qp - kp < W) if W else True)
        assert (vis == want).all()


def test_keep_rows():
    assert WP.keep_rows(2048, 8) == 2056
