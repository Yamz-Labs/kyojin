# SPDX-License-Identifier: MIT
"""matrix_bench floor: the slowest user, the worst of three servers, a bad cell, a refused cell, messages that carry several tokens. CPU only."""
import base64
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

TOOLS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tools")
sys.path.insert(0, TOOLS)
import matrix_bench as mb  # noqa: E402
import matrix_bench_floor as fl  # noqa: E402

FRENCH = "le journal est dans la maison et les valeurs sont une suite pour elle "


def reply(times, pieces, tokens, t0=0.0):
    return {"t": times, "pieces": pieces, "completion_tokens": tokens, "t0_abs": t0}


def test_rate_counts_tokens_not_messages():
    one = reply([1.0 + 0.1 * i for i in range(41)], ["abcd"] * 41, 41)
    four = reply([1.0 + 0.4 * i for i in range(11)], ["abcd" * 4] * 11, 44)          # same 10 tok/s, four tokens a message
    assert fl.user_rate(one) == pytest.approx(10.0)
    assert fl.user_rate(four) == pytest.approx(10.0)
    with pytest.raises(RuntimeError, match="never counted from messages"):
        fl.user_rate({**one, "completion_tokens": None})


def test_never_above_the_servers_own_rate():
    r = reply([1.0 + 0.1 * i for i in range(41)], ["abcd"] * 41, 41)                  # 10 tok/s as seen
    assert fl.user_rate({**r, "timings": {"predicted_per_second": 9.0}}) == pytest.approx(9.0)       # hidden tokens: the server's count
    assert fl.user_rate({**r, "timings": {"predicted_per_second": 12.0}}) == pytest.approx(10.0)


def test_the_slowest_user_is_the_cell():
    fast = reply([0.5 + 0.01 * i for i in range(101)], ["ab "] * 101, 101)
    slow = reply([2.0 + 0.05 * i for i in range(101)], ["ab "] * 101, 101)
    slow["t"][50:] = [x + 1.5 for x in slow["t"][50:]]                               # and one pause
    d = fl.decode_of([fast, slow])
    assert d["tok_s"] == pytest.approx(100 / 6.5, abs=0.01)
    assert d["ttft_s"] == 2.0 and d["gap_s"] == pytest.approx(1.55)


def cell(tok_s=50.0, ttft=1.0, passed=8, not_quiet=()):
    return {"tok_s": tok_s, "ttft_s": ttft, "gap_s": 0.1, "prompt_tok_s": 1000.0, "quality": {"passed": passed, "total": 8},
            "machine": {"not_quiet": list(not_quiet)}}


def test_worst_of_three_median_beside_and_spread():
    s = fl.summarize("u4", [cell(52, 1.0), cell(50, 1.1), cell(51, 1.05)])
    assert s["publishable"] and s["worst"]["tok_s"] == 50 and s["median"]["tok_s"] == 51 and s["worst"]["ttft_s"] == 1.1
    s = fl.summarize("u4", [cell(52), cell(40), cell(51)])
    assert not s["publishable"] and s["status"].startswith("cause to find") and s["worst"]["tok_s"] == 40


def test_bad_quality_refused_noisy_and_missing_cells_publish_nothing():
    s = fl.summarize("u4", [cell(), cell(passed=7), cell()])
    assert s["quality"] == "7/8" and s["worst"] == {} and "no speed" in s["status"] and not s["publishable"]
    s = fl.summarize("c128", [cell(), {"refused": "HTTP 413: prompt too long"}, cell()])
    assert s["status"].startswith("refused: HTTP 413") and s["worst"] == {}
    s = fl.summarize("u4", [cell(), cell(not_quiet=["1 other process(es) on the card"]), cell()])
    assert s["status"] == "machine not quiet" and not s["publishable"]
    assert not fl.summarize("u4", [cell(), cell()])["publishable"]


class Fake(BaseHTTPRequestHandler):
    """two or four tokens a message; knows the pass key, calls the tool, answers French, names the colour; `knobs` breaks one of these"""
    knobs: dict = {}
    seen: list = []
    made = 0                      # tokens generated so far, as /v1/stats counts them
    lock = threading.Lock()

    def log_message(self, *a):
        pass

    def _send(self, code, data):
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/v1/stats"):
            return self._send(200, json.dumps({"completion_tokens": Fake.made}).encode())
        if self.path.startswith("/v1/models"):
            return self._send(200, json.dumps({"data": [{"id": "m", "max_model_len": 133120}]}).encode())
        self._send(200, json.dumps({"status": "ok", "engine": "kyojin_core", "engine_sha": "abcdef12", "engine_backend": "Fake", "native": True,
                                    "vision": {"encodes": 0}}).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        if self.path == "/v1/tokenize":
            return self._send(200, json.dumps({"count": len(json.dumps(msgs, ensure_ascii=False)) // 4}).encode())
        if self.path == "/apply-template":
            return self._send(200, json.dumps({"prompt": "rendered " + json.dumps(msgs)[:200]}).encode())
        Fake.seen.append(body)
        text = json.dumps(msgs, ensure_ascii=False)
        head = re.search(r"Session (\d)\.(\w+?)\.(\w+?)\.[0-9a-f]+", text)
        server, name, user = head.groups() if head else ("0", "", "")
        if server == "3" and name == "u4" and Fake.knobs.pop("cut", None):              # ONE signal, whatever the number of requests
            signal.pthread_kill(threading.main_thread().ident, signal.SIGTERM)       # the lock cuts the claim
            time.sleep(0.5)
        if Fake.knobs.get("refuse") == name:
            return self._send(413, b'{"error": {"message": "prompt too long for the device memory"}}')
        last = msgs[-1]["content"]
        piece, per, step, total, call = "word " * 2, 2, 0.004, min(body["max_tokens"], 40), None
        if isinstance(last, list):
            png = base64.b64decode(last[1]["image_url"]["url"].split(",")[1])
            raw = zlib.decompress(png[41:41 + int.from_bytes(png[33:37], "big")])
            rgb = tuple(raw[112 * 673 + 1 + 112 * 3:][:3])
            piece = next(n for n, (c, _) in fl.ASB.COLORS.items() if c == rgb) + " "
        elif "What is the reference number" in last or "numéro de dossier indiqué" in last:
            key = re.search(r"(?:reference number of this conversation is|numéro de dossier de cette conversation est) (\d+)", text).group(1)
            piece, per = ("00000" if Fake.knobs.get("bad") == name else key) + " ", 1
        elif ask := re.match(r"(?:Call the read_file tool with the path|Appelle l'outil read_file avec le chemin) `([^`]+)`", last):
            call = ask.group(1)
        elif "français" in last or "toujours en français" in text:
            piece, per = FRENCH, 14
        if Fake.knobs.get("slow") == (server, name, user):
            step *= 4
        if name == "r18" and user.startswith("reader"):
            time.sleep(Fake.knobs.get("reader_s", 0.0))
        elif name == "r18" and body["max_tokens"] == 256:
            if "r18_step" in Fake.knobs:
                step, piece, per = Fake.knobs["r18_step"], "word " * 2, 2              # the French user too: 20 messages
        self.send_response(200)
        self.end_headers()

        def send(obj):
            self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
            self.wfile.flush()
        if body["max_tokens"] == 1:                                                  # a first token may carry no text
            send({"choices": [], "usage": {"prompt_tokens": len(text) // 4, "completion_tokens": 1}})
            self.wfile.write(b"data: [DONE]\n\n")
        elif call:
            send({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "read_file", "arguments": json.dumps({"path": call})}}]}}]})
            total = 8
            send({"choices": [], "usage": {"prompt_tokens": len(text) // 4, "completion_tokens": total}})
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            for _ in range(max(1, total // per)):
                time.sleep(step)
                with Fake.lock:
                    Fake.made += per
                send({"choices": [{"delta": {"content": piece}}]})
            send({"choices": [], "usage": {"prompt_tokens": len(text) // 4, "completion_tokens": total}})
            self.wfile.write(b"data: [DONE]\n\n")


class Server(ThreadingHTTPServer):
    request_queue_size = 64                                                        # ten users connect at once


@pytest.fixture
def server():
    Fake.knobs, Fake.seen = {}, []
    srv = Server(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def quiet(monkeypatch):
    monkeypatch.setattr(fl, "probe", lambda device, pid, backend="": {"other_processes": 0, "load": 0.5, "other_cpu_pct": 3.0, "power_limit_w": 300.0, "not_quiet": []})
    monkeypatch.setattr(fl, "git_state", lambda: ("abcdef1234567890", []))
    monkeypatch.setattr(fl.Watch, "__init__", lambda self, *a, **k: None)
    monkeypatch.setattr(fl.Watch, "done", lambda self: set())
    for k in list(os.environ):
        if k.startswith(("KYOJIN_", "MLX_")):
            monkeypatch.delenv(k)


def floor(url, out, *more):
    assert mb.main(["floor", "--base-url", url, "--device", "cuda", "--out", str(out), *more]) == 0
    rep = json.load(open(out / "floor.json"))
    return rep, {s["cell"]: s for s in rep["table"]}


def test_floor_run(server, quiet, tmp_path, capsys):
    Fake.knobs = {"slow": ("2", "u4", "1"), "bad": "u10", "refuse": "c128"}
    rep, table = floor(server, tmp_path)
    assert [len(r["cells"]) for r in rep["runs"]] == [7, 7, 7] and not rep["spoiled"]
    assert not any("warm_error" in json.load(open(f))["run"] for f in tmp_path.glob("claim*/claim.json"))
    assert len({tuple(r["order"]) for r in rep["runs"]}) == 3
    u4 = [r["cells"]["u4"] for r in rep["runs"]]
    assert u4[1]["tok_s"] == min(u4[1]["user_tok_s"]) == u4[1]["user_tok_s"][1]        # the slowest user of that server
    assert table["u4"]["worst"]["tok_s"] == u4[1]["tok_s"] < table["u4"]["median"]["tok_s"]
    assert table["u4"]["status"].startswith("cause to find") and table["u4"]["quality"] == "8/8"
    assert table["u10"]["worst"] == {} and "no speed" in table["u10"]["status"]
    assert table["c128"]["status"].startswith("refused: HTTP 413")
    for name in ("u1", "r18", "img", "c64"):
        assert table[name]["worst"]["tok_s"] > 0 and table[name]["quality"] == "8/8", (name, table[name], rep["runs"][0]["cells"][name])
    c64 = rep["runs"][0]["cells"]["c64"]
    assert c64["turn_prompt_tokens"] > c64["prompt_tokens"][0] and c64["turn_ttft_s"] > 0
    assert rep["runs"][0]["cells"]["r18"]["reader_prompt_tokens"] > 20000
    timed = [b for b in Fake.seen if b["max_tokens"] == 256]
    assert timed and all("temperature" not in b and "ignore_eos" not in b and b["tools"] for b in timed)
    out = capsys.readouterr().out
    row = next(ln for ln in out.splitlines() if ln.startswith("| 10 users"))
    assert row.split("|")[2].strip() == "-" and "do not publish" in row and "limit 300 W" in row
    assert (tmp_path / "floor.md").read_text().startswith("### ")


def test_budget_and_cells_drop_cells_never_servers(server, quiet, tmp_path):
    rep, table = floor(server, tmp_path, "--cells", "u1,u4,c64", "--time-budget", "0.001")
    assert len(rep["runs"]) == 3
    for r in rep["runs"]:
        assert "tok_s" in r["cells"]["u1"] and "not_run" in r["cells"]["u4"] and "not_run" in r["cells"]["img"]
    assert table["u4"]["status"] == "not run: over --time-budget"


def test_dirty_tree_is_refused_unless_said(server, quiet, tmp_path, monkeypatch):
    monkeypatch.setattr(fl, "git_state", lambda: ("abcdef1234567890", [" M tools/x.py"]))
    with pytest.raises(SystemExit, match="not clean"):
        floor(server, tmp_path)
    rep, table = floor(server, tmp_path, "--dirty-ok", "--cells", "u1")
    assert rep["spoiled"][0].startswith("DIRTY") and not table["u1"]["publishable"]
    assert "NOT PUBLISHABLE: DIRTY" in (tmp_path / "floor.md").read_text()


def test_claims_are_joined_and_an_interrupted_one_is_not_used(server, quiet, tmp_path, capsys):
    base = ["floor", "--base-url", server, "--device", "cuda", "--out", str(tmp_path)]

    def one(k, cells):
        assert mb.main([*base, "--server", str(k), "--cells", cells]) == 0
    one(1, "u1"), one(1, "u4"), one(2, "u1,u4")
    Fake.knobs = {"cut": "u4"}
    with pytest.raises(KeyboardInterrupt):
        one(3, "u1,u4")
    Fake.knobs = {}
    assert mb.main(["floor", "--report", str(tmp_path)]) == 0
    rep = json.load(open(tmp_path / "floor.json"))
    table = {t["cell"]: t for t in rep["table"]}
    assert len(rep["interrupted_claims"]) == 1 and rep["interrupted_claims"][0]["server"] == 3
    assert table["u1"]["status"] == "only 2 of 3 servers" and not table["u1"]["publishable"]   # the cut claim's finished u1 is not used
    assert len(rep["runs"][0]["claims"]) == 2 and "server 1 over 2 claims" in capsys.readouterr().out
    first = rep["runs"][0]["cells"]["u1"]["claim"]
    one(3, "u1,u4"), one(1, "u1")                                                           # done again; a re-run of a measured cell
    mb.main(["floor", "--report", str(tmp_path)])
    rep = json.load(open(tmp_path / "floor.json"))
    assert rep["runs"][0]["cells"]["u1"]["claim"] == first                                   # changes nothing
    assert {t["cell"]: t for t in rep["table"]}["u4"]["worst"]["tok_s"] > 0
    raw = (tmp_path / first / "raw.jsonl").read_text().splitlines()
    assert any(json.loads(x)["cell"] == "u1" and json.loads(x)["messages"] for x in raw)


def test_the_other_card_of_the_host_is_named(monkeypatch):
    def smi(query, what="gpu"):
        return [["0", "GPU-a", "15", "300.00"]] if what == "gpu" else [["GPU-a", "4242"], ["GPU-a", "77"]]
    monkeypatch.setattr(fl, "smi", smi)
    monkeypatch.setattr(fl, "kfd_pids", lambda: {900})
    monkeypatch.setattr(fl, "amd_busy", lambda: 88)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    c = fl.cards("cuda", {4242}, "CudaBackend")
    assert c["other_processes"] == 1 and c["power_limit_w"] == 300 and c["other_cards"] == ["AMD card: 1 process(es), 88 % busy"]
    c = fl.cards("cuda", {900}, "TorchRocmBackend")                                          # the AMD card measured, as --device cuda
    assert c["other_processes"] == 0 and c["other_cards"] == ["NVIDIA card 0: 2 process(es), 15 % busy"]


def test_the_started_server_is_the_protocol_one(server, quiet, tmp_path, monkeypatch):
    import serve_timeline as ST
    argvs = []

    class Proc:
        pid, returncode = 4242, None

        def __init__(self, argv, **kw):
            argvs.append(argv)

        def poll(self):
            return None
    monkeypatch.setattr(mb.subprocess, "Popen", Proc)
    monkeypatch.setattr(mb, "device_used", lambda device: None)
    monkeypatch.setattr(ST, "free_port", lambda: int(server.rsplit(":", 1)[1]))
    monkeypatch.setattr(ST, "wait_ready", lambda p, url, log, timeout=300.0: {"up_s": 1.0})
    monkeypatch.setattr(ST, "stop", lambda p: None)
    assert mb.main(["floor", "/packs/p", "--device", "cuda", "--out", str(tmp_path), "--cells", "u4"]) == 0
    assert len(argvs) == 3
    for argv in argvs:
        tail = argv[argv.index("--native-only"):]
        assert tail == ["--native-only", "-c", "133120", "--slots", "10"] and "--no-vision" not in argv


def test_beside_a_reader_and_a_reader_gone_too_soon():
    s = fl.summarize("r18", [{**cell(), "reader_beside_s": 0.4}, {**cell(), "reader_beside_s": 9.0}, {**cell(), "reader_beside_s": 9.0}])
    assert "reader overlapped" in s["status"] and not s["publishable"]


def test_the_frozen_texts_are_long_enough():
    t = fl.Texts()
    assert set(t.sha) == set(fl.TEXTS)
    for kind in fl.TEXTS:
        t.take(kind, 75000)                                                            # 18K tokens of any of them
    t.take("novel", 600000)                                                            # 128K tokens of one user


def test_r18_measures_the_turn_that_waits_and_the_users_already_writing(server, quiet, tmp_path):
    Fake.knobs = {"reader_s": 2.8, "r18_step": 0.2}                                  # 2 tokens a user every 0.2 s, for 4 s
    assert mb.main(["floor", "--base-url", server, "--device", "cuda", "--out", str(tmp_path), "--cells", "r18", "--server", "1"]) == 0
    mb.main(["floor", "--report", str(tmp_path)])
    rep = json.load(open(tmp_path / "floor.json"))
    c = rep["runs"][0]["cells"]["r18"]
    assert c["reader_beside_s"] >= 2.0 and c["after"]["reader_ahead_s"] >= 2.0
    mean = sum(c["beside_client_tok_s"]) / 4
    assert c["beside_engine_tok_s"] == pytest.approx(mean, rel=0.2)                   # the count in the engine agrees with the client's
    assert 4.0 < mean <= 10.5
    assert c["tok_s"] == pytest.approx(min(c["beside_engine_tok_s"], *c["beside_client_tok_s"]))
    rows = {t["cell"]: t for t in rep["table"]}
    assert "already writing" in rows["r18"]["name"] and "turn sent while" in rows["r18t"]["name"]
    assert "turn_ttft_s" not in rows["r18"]["worst"] and rows["r18t"]["worst"]["turn_ttft_s"] > 0
    assert "ttft_s" not in rows["r18t"]["worst"] and rows["r18t"]["quality"] == "8/8"


def test_a_reader_gone_before_the_turns_wait_is_said():
    rec = {**cell(), "reader_beside_s": 9.0, "after": {"tok_s": 40.0, "turn_ttft_s": 1.0, "gap_s": 0.1, "reader_ahead_s": 0.3}}
    s = fl.summarize("r18t", [fl.after_view(rec)] * 3)
    assert "done 0.3 s after the turns were sent" in s["status"] and not s["publishable"]
    assert s["worst"]["tok_s"] == 40.0 and "prompt_tok_s" not in s["worst"]


def clocked(tok_s, mhz, not_quiet=()):
    c = cell(tok_s, not_quiet=not_quiet)
    c["machine"]["clock_mhz"] = mhz
    return c


def test_a_lowered_clock_is_the_floor_and_a_foreign_load_voids():
    def judge(*cells):
        rep = {"runs": [{"cells": {"u4": c}} for c in cells]}
        fl.low_clock(rep)
        return fl.summarize("u4", list(cells))
    s = judge(clocked(50, 4600), clocked(22, 2600), clocked(51, 4550))
    assert s["publishable"] and s["worst"]["tok_s"] == 22 and "lowered CPU clock (1 of 3 servers, 2600 MHz)" in s["status"]
    s = judge(clocked(30, 2900), clocked(22, 2600), clocked(51, 4550))                 # one at full clock: nothing to compare it with
    assert s["publishable"] and s["worst"]["tok_s"] == 22
    s = judge(clocked(50, 4600), clocked(22, 2600), clocked(35, 4550))                 # two at full clock that do not agree
    assert s["status"].startswith("cause to find") and not s["publishable"]
    s = judge(clocked(50, 4600), clocked(22, 2600, ["another process used the GPU during the cell"]), clocked(51, 4550))
    assert s["status"] == "machine not quiet" and not s["publishable"]
    rep = {"runs": [{"cells": {"u4": c}} for c in (clocked(50, 4600), clocked(22, 2600), clocked(51, 4550))]}
    fl.low_clock(rep)
    assert "CPU 4600/2600 low/4550 MHz" in fl.machine_text(rep, "u4")


class Looks:
    """fl.Mac with a script of samples; the first look (at construction) covers the bench's own last cell"""
    script: list = []

    def __init__(self, server_pid):
        self.n = 0
        self.look()

    def look(self):
        busy, gpu, cpu = Looks.script[min(self.n, len(Looks.script) - 1)]
        self.n += 1
        return {"gpu_busy_pct": busy, "other_gpu_pct": gpu, "other_cpu_pct": cpu, "top": []}


@pytest.fixture
def looks(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(fl, "Mac", Looks)
    monkeypatch.setattr(fl.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    monkeypatch.setattr(fl.time, "monotonic", lambda: now[0])
    return now


def test_mac_waits_for_rest_after_our_own_work(looks):
    Looks.script = [(93, 0, 140), (60, 0, 130), (0, 0, 20), (0, 0, 10)]
    m = fl.probe("mlx", 4242)
    assert m["not_quiet"] == [] and m["gpu_busy_pct"] == 0 and len(m["rest"]) == 3 and looks[0] == 3.0


@pytest.mark.parametrize("sample, word", [((90, 80, 5), "another process uses the GPU"), ((2, 0, 300), "other processes use 300 %"),
                                          ((55, 0, 0), "GPU busy at 55 % at rest")])
def test_mac_a_load_that_stays_is_caught_after_a_bounded_wait(looks, sample, word):
    Looks.script = [sample]
    m = fl.probe("mlx", 4242)
    assert any(word in w for w in m["not_quiet"]) and fl.REST_MAX_S <= looks[0] <= fl.REST_MAX_S + 2


@pytest.mark.parametrize("sample, void", [((95, 40, 5), True), ((95, 0, 250), True), ((95, 2, 40), False)])
def test_mac_watch_voids_a_cell_for_a_foreign_load_only(monkeypatch, sample, void):
    monkeypatch.setattr(fl, "Mac", Looks)
    Looks.script = [sample]
    w = fl.Watch("mlx", {os.getpid(), 4242}, "mlx", every=0.01)
    time.sleep(0.2)
    assert bool(w.done()) is void


def test_gpu_time_by_process(monkeypatch):
    text = '''+-o AGXAccelerator  <class AGXAccelerator>
  |   "PerformanceStatistics" = {"Tiler Utilization %"=0,"Device Utilization %"=37}
  +-o AGXDeviceUserClient  <class AGXDeviceUserClient>
  |     "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=100},{"API"="Metal","accumulatedGPUTime"=20})
  |     "IOUserClientCreator" = "pid 173, WindowServer"
  +-o AGXDeviceUserClient  <class AGXDeviceUserClient>
        "AppUsage" = ()
        "IOUserClientCreator" = "pid 9, python"
  +-o AGXDeviceUserClient  <class AGXDeviceUserClient>
        "AppUsage" = ({"API"="Metal","accumulatedGPUTime"=5})
        "IOUserClientCreator" = "pid 173, WindowServer"
'''
    monkeypatch.setattr(fl, "sh", lambda argv: text)
    assert fl.gpu_clients() == (37, {173: 125, 9: 0})


gui = pytest.mark.skipif(sys.platform != "darwin" or subprocess.run(["launchctl", "print", f"gui/{os.getuid()}"], capture_output=True).returncode != 0,
                         reason="needs a macOS login session")
SLEEPER = [sys.executable, "-c", "import time; time.sleep(60)"]


def loaded(label):
    return subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/{label}"], capture_output=True).returncode == 0


def gone(pid, label, s=10.0):
    end = time.time() + s
    while (fl.launchd_job.alive(pid) or loaded(label)) and time.time() < end:
        time.sleep(0.05)
    return not fl.launchd_job.alive(pid) and not loaded(label)


@gui
def test_launchd_server_has_a_users_priority_and_leaves_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("KYOJIN_TEST_TOKEN", "nothing-secret")
    p = fl.launchd_job.Proc(SLEEPER, dict(os.environ), str(tmp_path / "server.log"))
    try:
        assert p.poll() is None and fl.priority(p.pid, p) == {"nice": 0, "qos": "default"}
        assert "KYOJIN_TEST_TOKEN" not in (tmp_path / "server.log.plist").read_text()
    finally:
        p.terminate()
    p.wait(15)
    assert gone(p.pid, p.label)


@gui
def test_launchd_server_that_ends_by_itself_is_seen(tmp_path):
    p = fl.launchd_job.Proc([sys.executable, "-c", "raise SystemExit(3)"], dict(os.environ), str(tmp_path / "server.log"))
    end = time.time() + 10
    while p.poll() is None and time.time() < end:
        time.sleep(0.05)
    p.remove()
    assert p.returncode == 3


@gui
def test_launchd_server_dies_with_a_killed_bench(tmp_path):
    code = (f"import os, sys, time; sys.path.insert(0, {TOOLS!r}); import launchd_job as L; "
            f"p = L.Proc({SLEEPER!r}, dict(os.environ), {str(tmp_path / 'server.log')!r}); print(p.pid, p.label, flush=True); time.sleep(60)")
    bench = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        pid, label = bench.stdout.readline().split()
    finally:
        bench.kill()                                                                  # what the lock does after its SIGTERM
        bench.wait()
    assert gone(int(pid), label, 5.0)


def test_the_checks_after_the_figures_are_not_watched(server, quiet, tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(fl.Watch, "done", lambda self: said.append(sum(b["max_tokens"] == 2048 for b in Fake.seen)) or set())
    assert mb.main(["floor", "--base-url", server, "--device", "cuda", "--out", str(tmp_path), "--cells", "img,u4", "--server", "1"]) == 0
    assert said == [0, 8]                                        # u4 and img: each watch ends before its own 8 checks
