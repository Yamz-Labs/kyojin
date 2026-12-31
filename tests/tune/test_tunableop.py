"""kyojin_core.tune.tunableop (CPU): file validators, file choice, merge, untuned keys, idle tuning through a stub child process."""
import os
import stat

import pytest

from kyojin_core.tune import tunableop as T

VAL = {"PT_VERSION": "2.12.0", "GCN_ARCH_NAME": "gfx1151", "HIPBLASLT_VERSION": "1-abc"}
K1 = "GemmTunableOp_Half_TN,tn_48_256_64_ld_64_64_48"
K2 = "GemmTunableOp_Half_TN,tn_48_384_64_ld_64_64_48"


def _file(path, vals, keys, sol="Gemm_Hipblaslt_1"):
    path.write_text("".join(f"Validator,{k},{v}\n" for k, v in vals.items()) + "".join(f"{k},{sol},0.1\n" for k in keys))
    return str(path)


def test_read_lines_and_usable(tmp_path):
    p = _file(tmp_path / "a.csv", VAL, [K1])
    vals, res = T.read_lines(p)
    assert vals == VAL and list(res) == [K1]
    assert T.usable(p, VAL) and T.usable(p, None)
    assert not T.usable(p, {**VAL, "PT_VERSION": "2.13.0"})
    assert not T.usable(_file(tmp_path / "e.csv", VAL, []), VAL)                  # validators only, no results
    assert T.read_lines(str(tmp_path / "missing.csv")) == ({}, {})


def test_choose_skips_a_stale_user_file(tmp_path):
    user = _file(tmp_path / "user.csv", {**VAL, "HIPBLASLT_VERSION": "0-old"}, [K1])
    shipped = _file(tmp_path / "shipped.csv", VAL, [K1])
    assert T.choose([user, shipped], VAL) == shipped
    assert T.choose([user, shipped], None) == user
    assert T.choose([str(tmp_path / "none.csv")], VAL) is None


def test_merge_never_writes_base_and_needs_equal_validators(tmp_path):
    base = _file(tmp_path / "base.csv", VAL, [K1])
    extra = _file(tmp_path / "extra.csv", VAL, [K1, K2], sol="Gemm_Hipblaslt_9")
    out = str(tmp_path / "out.csv")
    assert T.merge(base, extra, out) == 2
    vals, res = T.read_lines(out)
    assert vals == VAL and res[K1].split(",")[2] == "Gemm_Hipblaslt_9" and K2 in res
    with pytest.raises(ValueError):
        T.merge(base, extra, base)
    with pytest.raises(ValueError):
        T.merge(base, _file(tmp_path / "x.csv", {**VAL, "PT_VERSION": "9"}, [K2]), out)


def test_untuned_keys_dedup_minus_results(tmp_path):
    u = tmp_path / "untuned0.csv"
    u.write_text(f"{K1}\n{K2}\n{K2},extra\nValidator,x,y\n")
    assert T.untuned_keys(str(u), {K1: "x"}) == [K2]


def _stub(tmp_path, vals, fail=False):
    """a fake python: argv = -c CODE src out -> writes every src key as a result to out (or dies)"""
    s = tmp_path / "py"
    body = "exit 3\n" if fail else (
        'out="$4"; : > "$out"\n' + "".join(f'echo "Validator,{k},{v}" >> "$out"\n' for k, v in vals.items())
        + 'while read -r k; do echo "$k,Gemm_Hipblaslt_7,0.2" >> "$out"; done < "$3"\n')
    s.write_text("#!/bin/sh\n" + body)
    s.chmod(s.stat().st_mode | stat.S_IEXEC)
    return str(s)


def test_idle_tuner_merges_into_user_file_from_base(tmp_path):
    base = _file(tmp_path / "shipped.csv", VAL, [K1])
    u = tmp_path / "untuned0.csv"
    u.write_text(f"{K1}\n{K2}\n")
    res = str(tmp_path / "user" / "tunableop.csv")
    it = T.IdleTuner(res, str(u), base=base, python=_stub(tmp_path, VAL))
    assert it.pending() == [K2]
    assert it.step(8) == 1 and it.pending() == []
    vals, got = T.read_lines(res)
    assert vals == VAL and set(got) == {K1, K2}
    assert T.read_lines(base)[1].keys() == {K1}                                  # shipped never written
    assert not [f for f in os.listdir(tmp_path / "user") if f.endswith(".csv") and f != "tunableop.csv"]


def test_idle_tuner_dead_child_or_other_stack_adds_nothing(tmp_path):
    base = _file(tmp_path / "shipped.csv", VAL, [K1])
    u = tmp_path / "untuned0.csv"
    u.write_text(f"{K2}\n")
    res = str(tmp_path / "r.csv")
    it = T.IdleTuner(res, str(u), base=base, python=_stub(tmp_path, VAL, fail=True))
    assert it.step() == 0 and it.pending() == [] and not os.path.exists(res)    # skipped for this process
    it2 = T.IdleTuner(res, str(u), base=base, python=_stub(tmp_path, {**VAL, "PT_VERSION": "9"}))
    assert it2.step() == 0 and not os.path.exists(res)
