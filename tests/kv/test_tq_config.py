import pytest

from kyojin_core.kv import tq_format as F


def test_parse_and_bytes():
    assert F.parse_config({}) is None and F.parse_config({"KYOJIN_TQ": "off"}) is None
    assert F.parse_config({"KYOJIN_TQ": "6:6:4:256"}) == (6, 6, 4, 256)
    for bad in ("6:6:4", "a:6:4:2", "-1:6:4:2"):
        with pytest.raises(ValueError):
            F.parse_config({"KYOJIN_TQ": bad})
    assert F.bytes_per_token(4, 256, 4, 4) == 4 * (256 + 4) == 1040


def test_one_parser_for_every_backend():
    from kyojin_core.backends import mlx_tq_kv
    assert mlx_tq_kv.tq_config({"KYOJIN_TQ": "5:4:2:128"}) == dict(kbits=5, vbits=4, sink=2, window=128)
    with pytest.raises(ValueError):
        mlx_tq_kv.tq_config({"KYOJIN_TQ": "3:3:2:128"})


def test_one_spec_rule_for_plan_and_mlx():
    """ctx_plan._tq_ok and mlx_tq_kv.eligible take the same state specs (kv/tq_format.gqa_spec_ok)"""
    from kyojin_core.backends import mlx_tq_kv as K
    from kyojin_core.engine import ctx_plan as P
    cfg = dict(kbits=4, vbits=4, sink=4, window=256)
    base = dict(kind="kv", head_dim=128, n_kv=8)
    for extra, want in (({}, True), ({"window": 512}, False), ({"bias_sink": 1}, False), ({"kv_lora": 512}, False), ({"mla_dsa": {}}, False), ({"head_dim": 96}, False)):
        spec = {**base, **extra}
        assert K.eligible(spec, cfg) is want and P._tq_ok(spec, (4, 4)) is want, extra
    assert not P._tq_ok(base, None)
