"""SERVED_ENV: the native ext's V1-served bitwise launch knobs (grouped MoE prefill glue v2 + mpw2x) are set on ROCm when the caller
did not set them; the caller's env wins, other runtimes are untouched. Each knob must be one
the ext source reads at launch (a renamed getenv would silently drop the default)."""
import os
import re

from kyojin_core import ext


def test_served_env_set_on_rocm_only_and_caller_wins():
    env = {"EXL3_MPW2X": "0"}
    applied = ext.apply_served_env(env, hip=True)
    assert applied == {"EXL3_MPW_GLUE": "1"}
    assert env == {"EXL3_MPW2X": "0", "EXL3_MPW_GLUE": "1"}
    env = {}
    assert ext.apply_served_env(env, hip=True) == {"EXL3_MPW_GLUE": "1", "EXL3_MPW2X": "66"}
    assert ext.apply_served_env({}, hip=False) == {}


def test_served_env_knobs_are_read_by_the_ext_at_launch():
    src = open(os.path.join(os.path.dirname(ext.__file__), "csrc", "quant", "exl3_moe_prefill.cu")).read()
    reads = set(re.findall(r'getenv\("([A-Z0-9_]+)"\)', src))
    assert set(ext.SERVED_ENV) <= reads
    # glue v2 takes "1"; mpw2x takes an OPT value it instantiates (MPW2X(O, P) list)
    assert "glue_env[0] == '1'" in src
    assert re.search(r"MPW2X\(%s, 2\)" % ext.SERVED_ENV["EXL3_MPW2X"], src)
