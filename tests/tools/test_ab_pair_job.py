"""CPU tests of tools/ab_pair_job.py (fake cell commands only)."""
import os, sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
import ab_pair_job as ap


def test_self_test():
    assert ap.self_test() == 0


@pytest.mark.parametrize("port", ap.REFUSED_PORTS)
def test_refused_ports(port):
    with pytest.raises(SystemExit):
        ap.main(["--cell", "cmd", "--regex", "x", "--port", str(port)])


def test_generic_cmd_cell(tmp_path):
    code = "import os;print('V=%s' % (10 if os.environ['AB_PAIR_ARM']=='A' else 11))"
    res = ap.run(ap.build_parser().parse_args([
        "--cell", "cmd", "--regex", r"V=([\d.]+)", "--higher-is-better", "--temp-cmd", "echo 40",
        "--reps", "4", "--cell-args", '%s -c "%s"' % (sys.executable, code), "--out", str(tmp_path)]))
    assert abs(res["improvement_pct"] - 10.0) < 1e-6
    assert "SCAN, not a ship/kill decision" in res["text"]
    assert (tmp_path / "ab_pair.json").exists()


def test_build_cell_cmd_injects_out_and_port():
    c = ap.build_cell_cmd("mu", "/x/mu.py", "--tag t", "/o", 8417, python="py")
    assert c == ["py", "-u", "/x/mu.py", "--tag", "t", "--out", "/o", "--port", "8417"]
    c = ap.build_cell_cmd("decode", "/x/d.py", "--out /mine", "/o", 8417, python="py")
    assert c == ["py", "-u", "/x/d.py", "--out", "/mine"]
