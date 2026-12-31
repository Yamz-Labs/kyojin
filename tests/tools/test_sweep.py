"""tools/sweep.py: cells file (YAML subset == PyYAML on the shipped file), one cell at a time over the real HTTP stack (toy server), machine
rules (a busy port or a held lock is skipped, never stopped; family lanes refused; unset pack env named), stop escalation, explicit sampling."""
import json
import os
import socket
import subprocess
import sys
import threading

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import sweep as S                                                              # noqa: E402

CELLS = os.path.join(ROOT, "tools", "sweep_cells.yaml")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_yaml_subset():
    doc = S.parse_yaml("""
defaults:
  port: 8433   # comment
  env: {A: "1", B: x}
cells:
  - name: a
    serve: "python -m x --flag '#not a comment'"
    list: [1, 2.5, "three", true]
    nested:
      k: v
  - name: b
    machine: m
    url: http://h/x#frag
    empty:
plain:
  - 1
  - two
""")
    assert doc == {"defaults": {"port": 8433, "env": {"A": "1", "B": "x"}},
                   "cells": [{"name": "a", "serve": "python -m x --flag '#not a comment'", "list": [1, 2.5, "three", True], "nested": {"k": "v"}},
                             {"name": "b", "machine": "m", "url": "http://h/x#frag", "empty": None}],
                   "plain": [1, "two"]}


def test_shipped_cells_file():
    doc = S.parse_yaml(open(CELLS).read())
    yaml = pytest.importorskip("yaml")
    assert doc == yaml.safe_load(open(CELLS).read())                            # the stdlib reader reads the shipped file as PyYAML does
    cells = S.load_cells(CELLS)
    from matrix_bench import DENY_PORTS
    assert {c["machine"] for c in cells} >= {"cpu", "rtx", "strix", "mac"}
    for c in cells:
        assert c["spec_arm"]                                                    # F16: every spec cell carries the agreement column
        if c["machine"] != "cpu":
            assert c.get("target_model") and c.get("target_machine"), c["name"]
        if c.get("skip"):
            continue
        assert "{port}" in c["serve"] and int(c["port"]) not in DENY_PORTS
        assert not str(c.get("pack") or "").startswith(("/", "~")) and not str(c.get("python") or "").startswith(("/", "~")), c["name"]
        if c["machine"] != "cpu":
            assert str(c["pack"]).startswith("$")
        if c["machine"] == "mac":
            assert not c.get("wrapper") and "--slots" not in c["serve"] and c["lock"] == "$KYOJIN_MAC_LOCK"   # the whole sweep runs under extdisk-run
        if c["machine"] == "strix":
            assert c["port"] == 18310 and c["env"]["HIP_VISIBLE_DEVICES"] == "0"
    by = {c["name"]: c for c in cells}
    assert by["q27-rtx-32k"]["env"] == {"KYOJIN_KV_BITS": "4,4", "KYOJIN_NATIVE_ONLY": "1"} and "245760" in by["q27-rtx-245k"]["skip"]
    assert by["hy4-strix-64k"]["env"]["KYOJIN_TOKENIZER_DIR"] == "$KYOJIN_TOK_HY4" and "--device cuda --native-only" in by["glm-strix-500k"]["serve"]


def test_load_cells_merges_and_refuses(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("defaults:\n  env: {A: '1'}\n  users: 2\ncells:\n  - name: x\n    machine: m\n    serve: 'run {port}'\n    env: {B: '2'}\n")
    c = S.load_cells(str(p))[0]
    assert c["env"] == {"A": "1", "B": "2"} and c["users"] == 2 and c["port"] == S.DEFAULTS["port"]
    p.write_text("cells:\n  - name: x\n    machine: m\n")
    with pytest.raises(SystemExit, match="lacks serve"):
        S.load_cells(str(p))
    p.write_text("cells:\n  - {name: x, machine: m, serve: s}\n  - {name: x, machine: m, serve: s}\n")
    with pytest.raises(SystemExit, match="two cells named"):
        S.load_cells(str(p))


def test_argv_env_and_wrapper(monkeypatch):
    monkeypatch.setenv("KYOJIN_PACK_T", "/packs/t")
    c = {**S.DEFAULTS, "name": "t", "machine": "m", "pack": "$KYOJIN_PACK_T", "wrapper": "extdisk-run --x", "serve": "python -m srv --model {pack} --port {port} -c {ctx}"}
    a = S.argv_of(c)
    assert a[:2] == ["extdisk-run", "--x"] and a[2] == sys.executable and a[-5:] == ["/packs/t", "--port", "8433", "-c", "32768"]
    assert S.unresolved(c) == []
    assert "--pack-info" in (b := S.bench_argv(c, "http://h:1", "m", "o")) and b[b.index("--pack-info") + 1] == "t"   # the name, not the path
    assert S.unresolved({**c, "pack": "$KYOJIN_NOPE_X"}) == ["KYOJIN_NOPE_X"]
    monkeypatch.setenv("KYOJIN_PY_T", "/venv/bin/python")
    assert S.argv_of({**c, "wrapper": "", "python": "$KYOJIN_PY_T"})[0] == "/venv/bin/python"          # the server venv's interpreter
    assert S.unresolved({**c, "python": "$KYOJIN_PY_UNSET_Q"}) == ["KYOJIN_PY_UNSET_Q"]
    assert "--spec-arm" not in S.bench_argv({**c, "spec_arm": True}, "http://h:1", "m", "o")   # a runtime flip is not plain on torch: the twin is
    pl = S.bench_argv({**c, "spec_arm": True, "plain_bench_args": "--reps 2"}, "http://h:1", "m", "o", plain=True)
    assert pl[pl.index("--tag") + 1] == "sweep:t:plain" and pl[pl.index("--users") + 1] == "1" and pl[-2:] == ["--reps", "2"] and "--no-spec-cell" in pl
    sb = S.bench_argv({**c, "spec_bands": ["1K", "8K"]}, "http://h:1", "m", "o")
    assert sb[sb.index("--spec-bands") + 1] == "1K,8K"


def cell(tmp_path, **kw):
    return {**S.DEFAULTS, "name": "toy", "machine": "cpu", "serve": "python tests/tools/fixtures/toy_server.py --port {port} --ctx 4096 --delay 0.0001",
            "port": free_port(), "ctx": 2048, "users": 2, "budget_s": 60, "health_timeout_s": 30, "smoke": False, "gpu_mem": False,
            "text": "prose", "bench_args": "--no-cold --no-spec-cell --reps 1", "agree_long_tokens": 500, **kw}


def test_toy_cell_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    c = cell(tmp_path)
    r = S.run_cell(c, str(tmp_path))
    assert r["status"] == "ok" and r["stop"] == "SIGTERM" and r["model"] == "toy" and r["peak_rss_gb"] > 0
    assert r["metrics"]["llamacpp:tokens_predicted_total"] > 0 and "kyojin:sessions" in r["metrics"]
    assert not S.port_busy(c["port"])                                          # the server is gone
    b = json.load(open(tmp_path / "toy" / "matrix_bench.json"))
    assert b["tag"] == "sweep:toy" and b["bands"] and json.load(open(tmp_path / "toy" / "sweep_cell.json"))["status"] == "ok"


def test_main_runs_one_machine_and_writes_the_matrix(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    p = tmp_path / "cells.json"
    port = free_port()
    p.write_text(json.dumps({"cells": [{"name": "toy", "machine": "cpu", "serve": "python tests/tools/fixtures/toy_server.py --port {port} --ctx 12288 --delay 0.0001",
                                        "port": port, "ctx": 10240, "users": 2, "budget_s": 60, "health_timeout_s": 30, "smoke": False,
                                        "gpu_mem": False, "text": "prose", "bench_args": "--no-cold --no-spec-cell --reps 1",
                                        "target_model": "toy", "target_machine": "CPU", "spec_arm": True, "agree_long_tokens": 500},
                                       {"name": "other", "machine": "gpu", "serve": "false {port}"}]}))
    t = tmp_path / "T.md"
    t.write_text("## CPU\n| Model | Cell | V1 public | Source |\n|---|---|---|---|\n| toy | decode 1K | 10 | test |\n| toy | plain decode 1K | 9 | test |\n")
    tj = tmp_path / "T.json"                                                   # rows the Markdown cannot parse (the RTX free text)
    tj.write_text(json.dumps([{"model": "toy", "machine": "CPU", "metric": "users wall 2u", "ctx": "8K", "v1": 77.5, "source": "json"}]))
    out = tmp_path / "o"
    assert S.main(["--cells", str(p), "--machine", "cpu", "--out", str(out), "--targets", str(t), "--targets-json", str(tj)]) == 0
    sw = json.load(open(out / "sweep.json"))
    assert [c["cell"]["name"] for c in sw["cells"]] == ["toy"]                  # the other machine's cell is not run
    m = open(out / "MATRIX.md").read()
    assert "| decode | served | 1K |" in m and "| decode | plain | 1K |" in m and "| 9.00 |" in m     # the twin's rows meet the V1 plain target
    assert "| users wall 2u | - | 8K |" in m and "| 77.50 |" in m
    assert "| toy | cpu | cpu-fake | ok | 4/4 |" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--machine is required"):
        S.main(["--cells", str(p), "--out", str(out)])
    capsys.readouterr()
    p.write_text(json.dumps({"cells": json.load(open(p))["cells"] + [{"name": "gone", "machine": "cpu", "target_machine": "CPU", "target_model": "toy",
                                                                      "skip": "pack missing"}]}))
    assert S.main(["--cells", str(p), "--dry-run", "--targets", str(t)]) == 0
    dr = capsys.readouterr().out
    assert "== gone (cpu) SKIP: pack missing" in dr and "| CPU | toy | cell toy; skip: pack missing |" in dr and "KYOJIN_MAC_SPEC=0" not in dr


def test_machine_rules(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    with socket.socket() as s:                                                 # someone else's server on the port: skipped, left alone
        s.bind(("127.0.0.1", 0))
        s.listen()
        r = S.run_cell(cell(tmp_path, port=s.getsockname()[1]), str(tmp_path))
        assert r["status"] == "skipped" and "left running" in r["why"]
    from matrix_bench import DENY_PORTS
    assert S.run_cell(cell(tmp_path, port=sorted(DENY_PORTS)[0]), str(tmp_path))["status"] == "refused"
    lock = tmp_path / "LOCK"
    lock.write_text("owner=chef pid=1\n")
    r = S.run_cell(cell(tmp_path, lock=str(lock)), str(tmp_path))
    assert r["status"] == "skipped" and "owner=chef" in r["why"] and lock.exists()            # a held lock is never taken
    lock.unlink()
    r = S.run_cell(cell(tmp_path, lock=str(lock)), str(tmp_path))
    assert r["status"] == "ok" and not lock.exists()                            # taken for the cell, released after
    r = S.run_cell(cell(tmp_path, pack="$KYOJIN_UNSET_PACK_Z", serve="python -m x --model {pack} --port {port}"), str(tmp_path))
    assert r["status"] == "failed: env" and "KYOJIN_UNSET_PACK_Z" in r["why"]


def test_failed_start_and_stop_escalation(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    r = S.run_cell(cell(tmp_path, serve="python -c 'import sys; print(\"boom\"); sys.exit(3)' {port}"), str(tmp_path))
    assert r["status"] == "failed: start" and "code 3" in r["why"] and "boom" in r["server_log_tail"]
    p = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"],
                         stdout=subprocess.PIPE, start_new_session=True)
    p.stdout.readline()
    assert S.stop_server(p, 1.0) == "SIGKILL" and p.poll() is not None


def test_explicit_sampling_keys():
    src = open(os.path.join(ROOT, "tools", "matrix_bench.py")).read()
    assert '"temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0, "seed": 0' in src
    import client_smoke
    assert client_smoke.GREEDY == {"temperature": 0, "top_p": 1, "top_k": 0, "min_p": 0, "seed": 0}
    import inspect
    assert '"temperature": 0, "top_p": 1,' in (w := inspect.getsource(S.wait_ready)) and '"top_k": 0, "min_p": 0, "seed": 0' in w   # the readiness probe too


def test_ready_needs_an_answered_request():
    """/health answers while the engine still loads: ready only once a 1-token completion is answered"""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            b = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send(200, {"status": "ok"} if self.path == "/health" else {"data": [{"id": "m"}]})

        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self._send(200 if len(seen) >= 3 else 503, {"error": "loading"} if len(seen) < 3 else {"choices": []})
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    class P:
        def poll(self):
            return None
    try:
        mid, _ = S.wait_ready(f"http://127.0.0.1:{srv.server_address[1]}", P(), 30, None)
    finally:
        srv.shutdown()
    assert mid == "m" and len(seen) == 3 and seen[0]["max_tokens"] == 1 and seen[0]["top_k"] == 0 and seen[0]["temperature"] == 0


def test_spec_cell_gets_a_plain_twin_and_the_agreement(tmp_path, monkeypatch):
    """F16: spec_arm -> the same serve line restarted with KYOJIN_SPEC=0; greedy 4 prompts on both; plain decode rows filed as plain"""
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    r = S.run_cell(cell(tmp_path, ctx=10240, serve="python tests/tools/fixtures/toy_server.py --port {port} --ctx 12288 --delay 0.0001", spec_arm=True,
                        agree_long_tokens=2000), str(tmp_path))
    assert r["status"] == "ok" and r["plain"]["status"] == "ok" and r["plain"]["stop"] == "SIGTERM"
    ag = r["agreement"]
    assert ag["label"] == "4/4" and ag["verified"] and [p["prompt"] for p in ag["per_prompt"]] == ["code", "prose", "chat", "long"]
    assert all(p["draft_n"][0] > 0 and p["draft_n"][1] == 0 for p in ag["per_prompt"])               # the twin really ran without drafts
    rep = json.load(open(tmp_path / "toy" / "plain" / "matrix_bench.json"))
    assert rep["server_env"] == {"KYOJIN_SPEC": "0", "KYOJIN_MAC_SPEC": "0"} and rep["tag"] == "sweep:toy:plain"
    assert "server_env" not in json.load(open(tmp_path / "toy" / "matrix_bench.json"))
    import matrix_table
    assert {c["metric"] for c in matrix_table.cells(rep)} >= {"plain decode"} and "decode" not in {c["metric"] for c in matrix_table.cells(rep)}


def test_the_memory_sampler_is_over_when_stop_returns(monkeypatch):
    """a server that dies at once stops the sampler in its first sample: its `ps` outlived the cell, and the peaks were read before it wrote them"""
    inside = threading.Event()

    def sample(pid):
        inside.set()
        subprocess.run([sys.executable, "-c", "import time; time.sleep(0.3)"])
        return 7
    monkeypatch.setattr(S, "_tree_rss_kb", sample)
    mem = S.MemSampler(os.getpid(), gpu=False)
    mem.start()
    assert inside.wait(60)
    mem.stop()
    assert not mem.is_alive() and mem.peak_rss_kb == 7


def test_a_failed_twin_fails_the_cell(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    r = S.run_cell(cell(tmp_path, spec_arm=True, agree_long_tokens=500,
                        serve="python tests/tools/fixtures/toy_server.py --port {port} --ctx 4096 --delay 0.0001 --fail-when-plain"), str(tmp_path))
    assert r["status"] == "failed: plain twin" and r["plain"]["status"] == "failed: start" and "refusing" in "".join(r["plain"]["server_log_tail"])
    assert r["agreement"]["label"] == "error" and not S.port_busy(r["cell"]["port"])


def test_a_twin_that_still_drafts_is_not_filed_plain(tmp_path, monkeypatch):
    """an engine that ignores the kill flags: its 'plain' numbers would be spec numbers"""
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    r = S.run_cell(cell(tmp_path, spec_arm=True, serve="python tests/tools/fixtures/toy_server.py --port {port} --ctx 4096 --delay 0.0001 --ignore-spec-flag"),
                   str(tmp_path))
    assert r["status"] == "failed: plain twin" and r["plain"]["status"] == "failed: plain check"
    assert "server_env" not in json.load(open(tmp_path / "toy" / "plain" / "matrix_bench.json"))
    assert not r["agreement"]["verified"] and "chat: the plain run reported drafts" in r["agreement"]["why"]


def test_env_values_expand(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("KYOJIN_TOY_REPLY_SRC", "Expanded reply text. " * 8)
    r = S.run_cell(cell(tmp_path, env={"TOY_REPLY": "$KYOJIN_TOY_REPLY_SRC"}), str(tmp_path))
    assert r["status"] == "ok"
    assert json.load(open(tmp_path / "toy" / "spec_agree.json"))["replies"][1]["text"].startswith("Expanded reply text.")
    r = S.run_cell(cell(tmp_path, env={"KYOJIN_TOKENIZER_DIR": "$KYOJIN_TOK_UNSET_W"}), str(tmp_path))
    assert r["status"] == "failed: env" and "KYOJIN_TOK_UNSET_W" in r["why"]


def test_vision_gate_runs_after_the_server_on_its_device(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    c = cell(tmp_path, spec_arm=False, pack="$KYOJIN_PACK_TOYV",
             serve="python tests/tools/fixtures/toy_server.py --port {port} --ctx 4096 --delay 0.0001 --device rocm",
             vision_gate={"npz": "$KYOJIN_TOYV_NPZ", "tool": "tests/tools/fixtures/fake_vision_truth.py"})
    assert S.unresolved({**c, "pack": "x"}) == ["KYOJIN_TOYV_NPZ"]                 # the npz path comes from the machine's env too
    monkeypatch.setenv("KYOJIN_PACK_TOYV", str(tmp_path))
    monkeypatch.setenv("KYOJIN_TOYV_NPZ", str(tmp_path / "ref.npz"))
    monkeypatch.setenv("FAKE_VT_PORT", str(c["port"]))
    r = S.run_cell(c, str(tmp_path))
    vg = r["vision_gate"]
    assert r["status"] == "ok" and vg["ok"] is True and vg["result"]["gate"] is True
    assert vg["result"]["device"] == "cuda" and vg["result"]["pack"] == str(tmp_path) and vg["result"]["npz"] == str(tmp_path / "ref.npz")
    assert vg["result"]["server_port_busy"] is False                               # the tower had the device to itself
    monkeypatch.setenv("FAKE_VT_FAIL", "1")
    r = S.run_cell(c, str(tmp_path))
    assert r["status"] == "failed: vision gate" and r["vision_gate"]["ok"] is False
    r = S.run_cell({**c, "vision_gate": {"tool": "tools/no_such_gate.py"}}, str(tmp_path))
    assert r["status"] == "ok" and r["vision_gate"] == {"ok": None, "why": "tools/no_such_gate.py is not in this tree"}


def test_servers_run_without_the_disk_kv_tier_unless_a_disk_cell(tmp_path, monkeypatch):
    """the spec pass, its twin and the next sweep send the same prompts from new processes: a disk hit would be timed as prefill"""
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    dump = tmp_path / "env.jsonl"
    monkeypatch.setenv("TOY_ENV_DUMP", str(dump))
    assert S.run_cell(cell(tmp_path, spec_arm=True), str(tmp_path))["status"] == "ok"
    seen = [json.loads(x) for x in dump.read_text().splitlines()]
    assert seen == [{"KYOJIN_KV_DISK_OFF": "1", "KYOJIN_SPEC": None}, {"KYOJIN_KV_DISK_OFF": "1", "KYOJIN_SPEC": "0"}]   # spec pass, plain twin
    assert "KYOJIN_KV_DISK_OFF" not in S.server_env({"kv_disk": True}) and S.server_env({"env": {"KYOJIN_KV_DISK_OFF": "0"}})["KYOJIN_KV_DISK_OFF"] == "0"


def test_the_twin_runs_no_smoke(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    names = []
    monkeypatch.setattr(S, "run_step", lambda name, argv, log, timeout: names.append(name) or {"step": name, "exit": 0, "s": 0.0, "log": ""})
    r = S.run_cell(cell(tmp_path, smoke=True, spec_arm=True, agree_long_tokens=500), str(tmp_path))
    assert r["status"] == "ok" and names == ["matrix_bench", "client_smoke", "matrix_bench"]          # spec pass: bench + smoke; twin: bench only
    assert [s["step"] for s in r["plain"]["steps"]] == ["matrix_bench", "spec_agree"]


def test_spec_agree_compare():
    import spec_agree as A

    def run(texts, drafts):
        return {"replies": [{"prompt": n, "text": t, "completion_tokens": len(t), "draft_n": d} for n, t, d in zip(("code", "prose", "chat", "long"), texts, drafts)]}
    same = ["a b", "c d", "e", "f g h"]
    r = A.compare(run(same, [5, 5, 5, 5]), run(same, [0, 0, 0, 0]))
    assert r["label"] == "4/4" and r["verified"] and r["identical"] == 4
    r = A.compare(run(same, [5] * 4), run(["a b", "c X", "e", "f g h"], [0] * 4))
    assert r["label"] == "3/4" and r["per_prompt"][1]["common_prefix_chars"] == 2 and not r["per_prompt"][1]["identical"]
    r = A.compare(run(same, [5, 0, 5, 5]), run(same, [0] * 4))                       # one spec reply drafted nothing: not a spec-vs-plain proof
    assert r["label"] == "unverified (4/4)" and "prose: the spec run reported no drafts" in r["why"]
    r = A.compare(run(same, [5] * 4), run(same, [0, 0, 3, 0]))                       # the 'plain' server drafted: a runtime flip that did not take
    assert not r["verified"] and "chat: the plain run reported drafts" in r["why"]
    a, b = run(same, [5] * 4), run(same, [0] * 4)
    b["replies"][3]["completion_tokens"] += 1                                         # same text, another token count: not identical
    assert A.compare(a, b)["identical"] == 3
    assert A.long_prompt(500) == A.long_prompt(500) and 1600 <= len(A.long_prompt(500)) < 2400 and A.long_prompt(500).rstrip().endswith("Answer:")


def test_spec_agree_collect_sends_greedy_keys(tmp_path, monkeypatch):
    import spec_agree as A
    seen = []

    def fake_post(url, body, timeout):
        seen.append((url, body))
        if url.endswith("/chat/completions"):
            return {"choices": [{"message": {"content": "x", "reasoning_content": "r"}, "finish_reason": "length"}], "usage": {"completion_tokens": 2}}
        return {"choices": [{"text": "y", "finish_reason": "length"}], "usage": {"completion_tokens": 1}, "timings": {"draft_n": 4, "tau": 2.0}}
    monkeypatch.setattr(A, "post", fake_post)
    r = A.collect("http://h:1/v1", "m", long_tokens=100)
    assert [u.rsplit("/v1", 1)[1] for u, _ in seen] == ["/completions", "/completions", "/chat/completions", "/completions"]
    assert all(b["temperature"] == 0 and b["top_k"] == 0 and b["min_p"] == 0 and b["top_p"] == 1 and b["seed"] == 0 and b["max_tokens"] == 128
               and not b["stream"] for _, b in seen)
    assert r["replies"][2]["text"] == "r\x00x" and r["replies"][0]["draft_n"] == 4 and r["replies"][2]["draft_n"] == 0


TARGETS = """## Strix Halo (gfx1151, 128 GB)
| Model | Cell | V1 public | Source |
|---|---|---|---|
| GLM-5.3-Flash EXL3 | prefill 8K | 633 | b |
| GLM | decode 8K | 32.3 | b |
| GLM | users / sampling | 1 request at a time, greedy only | r |
| DS4.1-Flash-1017 (763B) | SSD expert tier, experimental | decode 5-11 tok/s | s |
| Inkling 2 Mini, Q27, ERNIE 5.5 | all | not in public V1 | - |
## RTX 3090 (24 GB)
| Model | Cell | V1 public | Source |
|---|---|---|---|
| Qwen3.8-27B (turboderp SC 4.0 bpw) | decode / prefill (card, context not stated) | 75 / 1621 | r |
| Q27 | max context as shipped | -c 245760 | r |
"""


def test_coverage_names_every_row(tmp_path, capsys):
    cells = [{"name": "glm", "machine": "strix", "target_machine": "Strix Halo", "target_model": "GLM-5.3-Flash EXL3", "serve": "x"},
             {"name": "ds", "machine": "strix", "target_machine": "Strix Halo", "target_model": "DS4.1-Flash-1017 (763B)", "skip": "F19 owner"},
             {"name": "q", "machine": "rtx", "target_machine": "RTX 3090", "target_model": "Qwen3.8-27B (turboderp SC 4.0 bpw)", "covers": ["Q27"],
              "serve": "x"},
             {"name": "q245", "machine": "rtx", "target_machine": "RTX 3090", "target_model": "Q27", "skip": "OOM at 245K"},
             {"name": "ink", "machine": "rtx", "target_machine": "RTX 3090", "target_model": "Inkling 2 Mini", "serve": "x"}]   # wrong machine
    rows = {(h.split(" (")[0], m): how for h, m, how in S.coverage(cells, TARGETS)}
    assert rows == {("Strix Halo", "GLM-5.3-Flash EXL3"): "cell glm",                  # 'GLM' resolves to the section's full name
                    ("Strix Halo", "DS4.1-Flash-1017 (763B)"): "skip: F19 owner",
                    ("Strix Halo", "Inkling 2 Mini"): "MISSING", ("Strix Halo", "Q27"): "MISSING", ("Strix Halo", "ERNIE 5.5"): "MISSING",
                    ("RTX 3090", "Qwen3.8-27B (turboderp SC 4.0 bpw)"): "cell q", ("RTX 3090", "Q27"): "cell q; skip: OOM at 245K"}
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"cells": cells}))
    t = tmp_path / "T.md"
    t.write_text(TARGETS)
    assert S.main(["--cells", str(p), "--coverage", str(t)]) == 1 and "| Strix Halo (gfx1151, 128 GB) | ERNIE 5.5 | MISSING |" in capsys.readouterr().out
    p.write_text(json.dumps({"cells": cells + [{"name": "rest", "machine": "strix", "target_machine": "Strix Halo", "target_model": "Q27",
                                                "covers": ["Inkling 2 Mini", "ERNIE 5.5"], "serve": "x"}]}))
    assert S.main(["--cells", str(p), "--coverage", str(t)]) == 0


def test_skip_cell_is_listed_not_run(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    p = tmp_path / "c.yaml"
    p.write_text("cells:\n  - name: big\n    machine: cpu\n    skip: 'OOM at 245K'\n")
    c = S.load_cells(str(p))[0]                                                 # no serve line needed
    r = S.run_cell(c, str(tmp_path))
    assert r["status"] == "skip" and r["why"] == "OOM at 245K" and "steps" in r and not r["steps"] and "| skip: OOM at 245K |" in S.summary([r])
    targets = tmp_path / "T.md"
    targets.write_text("## CPU\n| Model | Cell | V1 public | Source |\n|---|---|---|---|\n| toy | decode 1K | 10 | t |\n")
    m = S.matrix([r], str(tmp_path), [str(targets)], [{**c, "target_machine": "CPU", "target_model": "toy"}])
    assert "| CPU | toy | skip: OOM at 245K |" in open(m).read()                 # the gap shows in MATRIX.md


def test_a_server_without_drafts_is_its_own_plain_run(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    r = S.run_cell(cell(tmp_path, serve="python tests/tools/fixtures/toy_server.py --port {port} --ctx 4096 --delay 0.0001 --no-drafts"), str(tmp_path))
    assert r["status"] == "ok" and "plain" not in r and r["agreement"]["label"] == "no drafts (plain server)"
    assert json.load(open(tmp_path / "toy" / "matrix_bench.json"))["server_env"] == S.PLAIN_ENV


def test_sigterm_stops_the_running_server(tmp_path):
    port = free_port()
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"cells": [{"name": "toy", "machine": "cpu", "port": port, "ctx": 2048, "smoke": False, "gpu_mem": False,
                                        "serve": "python tests/tools/fixtures/toy_server.py --port {port} --ctx 4096 --delay 0.2",
                                        "health_timeout_s": 30, "bench_args": "--no-cold --no-spec-cell --reps 1", "text": "prose"}]}))
    sw = subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "sweep.py"), "--cells", str(p), "--machine", "cpu", "--out", str(tmp_path / "o")],
                          cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    import time
    try:
        t0 = time.monotonic()
        while not S.port_busy(port):                                            # the cell's server is up (the bench is running)
            assert time.monotonic() - t0 < 30 and sw.poll() is None
            time.sleep(0.2)
        time.sleep(1.5)
        sw.terminate()
        assert sw.wait(30) == 130 and "server was stopped" in sw.stdout.read()
        assert not S.port_busy(port)                                            # no orphan server holding the GPU
        sj = json.load(open(tmp_path / "o" / "sweep.json"))
        assert sj["interrupted"] and sj["cells"] == []
    finally:                                                                    # a failing run must not leave the toy server behind either
        sw.kill()
        pids = subprocess.run(["lsof", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"], capture_output=True, text=True).stdout.split()
        for pid in pids:
            os.kill(int(pid), 9)


def test_metrics_parse():
    m = S.parse_metrics("# HELP x\n# TYPE x counter\nllamacpp:tokens_predicted_total 12\nkyojin:sessions 4\nbad line here x\n")
    assert m == {"llamacpp:tokens_predicted_total": 12.0, "kyojin:sessions": 4.0}


def test_cell_rule_five_reads_for_multi_user_and_spec_cells():
    """A multi-user or spec cell = 5 reads; the plain cell and the plain twin are not covered."""
    c = {**S.DEFAULTS, "name": "m", "machine": "m", "users": 4, "env": {}, "bench_args": "--no-spec-cell --bands 8K --reps 3"}
    a = S.bench_argv(c, "http://h:1", "m", "o")
    assert S.reads_for(c) == 5 and a[a.index("--reps") + 1] == "5" and a[a.index("--decode-reps") + 1] == "5" \
        and a[a.index("--users-reps") + 1] == "5" and "--spec-reps" not in a
    cs = {**S.DEFAULTS, "name": "s", "machine": "m", "users": 1, "env": {}, "bench_args": "--bands 8K --reps 3"}
    b = S.bench_argv(cs, "http://h:1", "m", "o")
    assert S.reads_for(cs) == 5 and b[b.index("--spec-reps") + 1] == "5" and b[b.index("--reps") + 1] == "5" and "--users-reps" not in b
    cp = {**S.DEFAULTS, "name": "p", "machine": "m", "users": 1, "env": {"KYOJIN_SPEC": "0"}, "bench_args": "--bands 8K --no-spec-cell --reps 3"}
    ap = S.bench_argv(cp, "http://h:1", "m", "o")
    assert S.reads_for(cp) == 1 and ap[ap.index("--reps") + 1] == "3" and "--users-reps" not in ap
    assert "--users-reps" not in S.bench_argv(c, "http://h:1", "m", "o", plain=True)      # the plain twin stays out of the rule
    c8 = {**c, "bench_args": "--no-spec-cell --reps 8"}
    a8 = S.bench_argv(c8, "http://h:1", "m", "o")
    assert a8[a8.index("--reps") + 1] == "8"                                             # a cell asking more keeps its own count


def test_reads_report_median_minmax_and_unstable_verdict():
    mb = {"bands": {"8K": {"users": {"agg_wall_tok_s": 100.0, "samples": [96, 100, 104, 98, 102]},
                            "users_warm": {"agg_decode_tok_s": 120.0, "samples": [118, 120, 122, 119, 121]},
                            "decode": {"tok_s": 50.0, "samples": [48, 50, 52, 49, 51]}}}}
    c = {**S.DEFAULTS, "name": "m", "machine": "m", "users": 4, "env": {}}
    r = S.reads_report(mb, c)
    assert r["verdict"] == "OK" and r["reads"] == 5 and "cause" not in r
    m = r["metrics"]["bands.8K.users.agg_wall_tok_s"]
    assert m["median"] == 100.0 and m["min"] == 96.0 and m["max"] == 104.0 and abs(m["spread_pct"] - 8.0) < 1e-9
    mb2 = json.loads(json.dumps(mb))
    mb2["bands"]["8K"]["users"]["samples"] = [60, 100, 104, 98, 140]
    r2 = S.reads_report(mb2, c)
    assert r2["verdict"] == "UNSTABLE" and "bands.8K.users.agg_wall_tok_s" in r2["cause"] \
        and "80.0 pct" in r2["cause"] and "> 15 pct" in r2["cause"]
    assert S.reads_report(mb, c, plain=True) is None                                       # plain twin: not covered
    cs = {**S.DEFAULTS, "name": "s", "machine": "m", "users": 1, "env": {}}
    mbs = {"bands": {"8K": {"decode": {"tok_s": 30.0, "samples": [25, 30, 35, 28, 32]}}},
           "spec_cell": {"prose": {"8K": {"tok_s": 26.0, "samples": [20, 26, 30, 24, 28]}}}}
    rs = S.reads_report(mbs, cs)
    assert rs["verdict"] == "UNSTABLE" and "spec_cell.prose.8K.tok_s" in rs["cause"]        # 38.5 pct is the worst spread
    assert S.reads_report(mbs, {**cs, "env": {"KYOJIN_SPEC": "0"}}) is None                  # plain cell: not covered


def test_resident_one_server_per_key(tmp_path, monkeypatch):
    """cells with the same launch config share one server (one start); a different port/serve starts its own; the plain twin runs after"""
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("KYOJIN_SPEC", raising=False)
    port = free_port()
    a = cell(tmp_path, name="ra", port=port, spec_arm=True)
    b = cell(tmp_path, name="rb", port=port, spec_arm=False)
    c = cell(tmp_path, name="rc", port=free_port(), spec_arm=False)
    recs = S.run_resident([a, b, c], str(tmp_path))
    starts = [json.load(open(p))["cells"] for p in sorted(tmp_path.glob("_resident_*/resident.json"))]
    assert starts == [["ra", "rb"], ["rc"]]                                # one start for the two sharing cells
    assert recs["rb"]["resident"]["prior_cells_on_server"] == ["ra"]
    assert recs["ra"]["status"] == "ok" and recs["rb"]["status"] == "ok" and recs["rc"]["status"] == "ok"
    S.finish_arms([a, b, c], recs, str(tmp_path))
    assert recs["ra"]["plain"]["status"] == "ok" and "plain" not in recs["rb"]
    assert not any(S.port_busy(x["port"]) for x in (a, b, c))              # every server is gone
