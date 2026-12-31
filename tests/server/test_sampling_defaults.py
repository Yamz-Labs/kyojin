# SPDX-License-Identifier: MIT
"""A pack's generation_config.json: top_k <= 0 means disabled, and one bad key costs that key alone."""
import argparse
import json

import pytest

from kyojin_core.server import pack_config
from kyojin_core.server import sampling_defaults as SD


def _served(tmp_path, gc, argv=()):
    (tmp_path / "generation_config.json").write_text(json.dumps(gc))
    ap, said = argparse.ArgumentParser(), []
    SD.add_args(ap)
    d, eff = SD.for_pack(ap.parse_args(list(argv)), str(tmp_path), log=said.append)
    return d, eff, [m for m in said if "is ignored" in m]


@pytest.mark.parametrize("top_k", [-1, -1.0, 0])
def test_a_disabled_top_k_keeps_the_temperature(tmp_path, top_k):
    d, eff, said = _served(tmp_path, {"temperature": 0.9, "top_k": top_k})
    assert d == {"temperature": 0.9, "top_k": 0} and eff["temperature"]["source"] == "pack" and not said


@pytest.mark.parametrize("key,value", [("top_p", 7.0), ("temperature", -2), ("min_p", "x"), ("top_k", float("inf")), ("top_p", True)])
def test_a_bad_key_is_dropped_alone(tmp_path, key, value):
    gc = {"temperature": 0.9, "top_p": 0.95, "top_k": 20, "min_p": 0.01, key: value}
    d, eff, said = _served(tmp_path, gc)
    assert {k: v for k, v in d.items() if k != key} == {k: v for k, v in gc.items() if k != key} and eff[key]["source"] == "greedy"
    assert d.get(key, 0.0) == 0.0                                      # absent, or the greedy temperature
    assert len(said) == 1 and key in said[0]


def test_a_flag_still_wins(tmp_path):
    d, eff, _ = _served(tmp_path, {"temperature": 0.9, "top_k": -1}, ["--default-temperature", "0"])
    assert d["temperature"] == 0.0 and eff["temperature"]["source"] == "flag"


def test_a_greedy_pack_stays_empty():
    assert pack_config.sampling({"do_sample": False, "temperature": 0.9}) == {}
