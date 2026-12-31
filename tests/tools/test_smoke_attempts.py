"""tools/smoke_matrix.sh host sampler (_host_sample, /proc -> one line) and attempt keeper (_keep_attempt): extracted and run in bash."""
import json
import os
import re
import subprocess
import sys

SM = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "smoke_matrix.sh")


def _func(name: str) -> str:
    src = open(SM).read()
    m = re.search(rf"^([ \t]*){name}\(\) \{{.*?^\1\}}", src, re.S | re.M)
    assert m, name
    return m.group(0)


def test_host_sample_line_from_proc_files(tmp_path):
    vm = tmp_path / "vmstat"
    vm.write_text("nr_free_pages 1\npswpin 11\npswpout 22\npgmajfault 33\npgscan_kswapd 44\npgscan_direct 55\n"
                  "allocstall_dma 1\nallocstall_normal 2\nallocstall_movable 3\n")
    st = tmp_path / "stat"
    # cpu user nice system idle iowait irq softirq ...
    st.write_text("cpu  100 5 20 1000 7 3 2 0 0 0\ncpu0 1 1 1 1 1 1 1 0 0 0\nprocs_running 4\nprocs_blocked 0\n")
    fn = _func("_host_sample").replace("/proc/vmstat", str(vm)).replace("/proc/stat", str(st))
    out = subprocess.run(["bash", "-c", fn + "\n_host_sample"], capture_output=True, text=True, check=True).stdout.split()
    assert len(out) == 10
    assert float(out[0]) > 1e9                                     # epoch
    assert out[1:7] == ["11", "22", "33", "44", "55", "6"]           # swap in/out, majflt, kswapd/direct scans, allocstall sum
    assert out[7:] == [str(100 + 5 + 20 + 3 + 2), str(130 + 1000 + 7), "4"]   # busy, total jiffies, procs_running
    sys.path.insert(0, os.path.join(os.path.dirname(SM)))
    import smoke_host
    (tmp_path / "h.txt").write_text(" ".join(out) + "\n")
    assert len(smoke_host.read_samples(str(tmp_path / "h.txt"))) == 1   # the format smoke_host parses


def test_keep_attempt_copies_and_numbers(tmp_path):
    out_dir = tmp_path / "run"
    md = out_dir / "fn"
    (md / "mb").mkdir(parents=True)
    json.dump({"bands": {"8K": {"decode": {"samples": [35.5, 29.6, 30.3]}}}}, open(md / "mb" / "matrix_bench.json", "w"))
    (md / "srv.log").write_text("srv\n")
    (md / "host_samples.txt").write_text("1 0 0 0 0 0 0 0 0 1\n")
    fn = _func("_keep_attempt")
    env = dict(os.environ, OUT_DIR=str(out_dir), PY=sys.executable, MACHINE="rocm-apu")
    script = "set -euo pipefail\n" + fn + "\n_keep_attempt fn\n_keep_attempt fn\n_keep_attempt glm\n"
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    assert (md / "attempts" / "1" / "mb" / "matrix_bench.json").is_file()
    assert (md / "attempts" / "1" / "srv.log").read_text() == "srv\n"
    assert (md / "attempts" / "1" / "host_samples.txt").is_file()
    assert (md / "attempts" / "2" / "mb" / "matrix_bench.json").is_file()       # numbered, never overwritten
    assert (md / "mb" / "matrix_bench.json").is_file()                          # the live attempt is untouched (copy, not move)
    assert not (out_dir / "glm").exists()                                       # nothing to keep: no-op
    assert "[smoke] rocm-apu/fn attempt 1 kept: decode_8K [35.5, 29.6, 30.3]" in r.stderr
