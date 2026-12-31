import os
import re
import subprocess

import pytest

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "smoke_matrix.sh")


def _salts_per_try(tmp_path, attempt):
    """Run smoke_matrix's real in-server rerun loop (`for _try in 1 2`) inside outer pass `attempt`, with a fake bench that
    records its argv and every try reporting contention, so both tries run against the same (fake) server. run_cmd carries
    the outer pass's salt as run_one_model builds it (s0, then s0r<attempt>)."""
    src = open(SCRIPT).read()
    m = re.search(r"\n(\s*)for _try in 1 2; do\n.*?\n\1done\n", src, re.S)
    assert m, "in-server rerun loop not found"
    loop = m.group(0)
    rec = tmp_path / "argv.txt"
    fake = tmp_path / "fake_bench.sh"
    fake.write_text(f'#!/usr/bin/env bash\necho "$*" >> "{rec}"\n')
    fake.chmod(0o755)
    outer = "s0" if attempt <= 1 else f"s0r{attempt}"
    harness = f"""
set -u
f() {{
  local MACHINE=mac name=m mdir="{tmp_path}" tbin="" sp=$$ _clk_pid="" SMOKE_ATTEMPT={attempt}
  local run_cmd=("{fake}" run --out x --prompt-salt {outer})
  _check_foreign() {{ echo "pid 1 foreign"; }}
  sleep() {{ :; }}
  {loop}
}}
f
"""
    subprocess.run(["bash", "-c", harness], check=True, capture_output=True, text=True, timeout=30)
    runs = rec.read_text().splitlines()
    return [re.findall(r"--prompt-salt (\S+)", r)[-1] for r in runs]   # argparse: the last --prompt-salt wins


@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_in_server_rerun_never_resends_the_same_cold_prompt(tmp_path, attempt):
    # try 2 talks to the SAME server: a byte-identical cold-gate prompt is answered by a prompt-end prefix snapshot
    # ('cold prefill reported 8236 cached tokens', mac-sdpalen 12-13 18:25 REJECT); the rerun must use another salt, also
    # inside an outer retry pass whose first try already sends s0r<attempt>.
    salts = _salts_per_try(tmp_path, attempt)
    assert len(salts) == 2
    assert salts[0] != salts[1]
    assert salts[1] not in {"s0", "s0r2", "s0r3"}
