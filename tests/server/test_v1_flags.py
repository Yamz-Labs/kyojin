"""F7 V1 CLI compatibility (server/v1_flags.py): every flag of the published V1 servers is accepted by `python -m kyojin_core.server` and
either reaches its V2 knob (argument, environment, request default) or stops the server before the pack loads with a message that names the
V2 way. A V1 command line never fails with argparse's 'unrecognized arguments' and never runs with a flag silently ignored."""
import json
import threading
import urllib.request

import pytest

from kyojin_core.server.mlx_meta import Meta as _MetaBase
from kyojin_core.chat import registry
from kyojin_core.server import App, make_server
from kyojin_core.server import http as H
from kyojin_core.server import v1_flags as V
from tests.server.fakes import ByteTok, FakeEngine, FakeFamily

# every long flag of the V1 servers (tools/*/serve.py of the 1.x tree and the Mac server), as published
V1_FLAGS = """--admin-knobs --cache-bits --cache-limit-mb --ced-tail --chat-template --ctx --decode-per-chunk --default-max-new --default-max-tokens
--default-min-p --default-reasoning-effort --default-temperature --default-thinking --default-top-k --default-top-p --dflash --dflash-adapt
--dflash-dir --draft-auto --draft-conf --draft-confidence --draft-cost --draft-fill-rows --draft-policy --drafter --dynamic-draft --engine-opt
--exact-prefix-cache --family --gguf-mtp --host --image-cache-dir --image-cache-dir-lock-s --image-cache-dir-max-gb --image-cache-format
--image-cache-items --image-cache-mb --k-bits --kv --kv-budget --kv-disk --kv-disk-block --kv-disk-gib --kv-mode --kvwin --loader --max-batch
--max-chunk --max-ctx --max-history --model --model-id --mtp-depth --mtp-head --ndt --ngram --ngram-ram --no-ced --no-dflash --no-kv-disk
--no-spec-gate --no-thinking --no-uncensor --no-vision --num-draft --port --prefill-chunk --prefix-block --prefix-cache-mb --print-config
--reasoning-effort --row-budget --row-cost --sched-chunk --sessions --slot-save-path --slots --spec-gate --spec-gate-reset-per-request
--thinking --tokenizer --tq-sink --tq-window --v-bits --no-dynamic-draft""".split()
SWITCHES = {f for f, r in V.ROWS.items() if not r[1]} | {"--no-thinking", "--no-vision"}   # V2 switches of __main__
VALUE = {"--image-cache-format": "fp16", "--chat-template": "tpl.jinja", "--draft-policy": "mix", "--thinking": "off", "--default-thinking": "off", "--kv": "6,6",
         "--default-reasoning-effort": "low", "--reasoning-effort": "low", "--family": "qwen", "--tokenizer": "tok", "--host": "127.0.0.1",
         "--model-id": "m", "--model": ".", "--default-top-p": "0.9", "--default-min-p": "0.05", "--default-temperature": "0.7",
         "--kv-mode": "tq", "--ngram": "5", "--draft-conf": "0.5", "--draft-confidence": "0.5", "--ced-tail": "exact",
         "--dflash-adapt": "off"}
ENV = ("KYOJIN_SPEC", "KYOJIN_SPEC_DEPTH", "KYOJIN_SPEC_LOOKUP", "KYOJIN_PREFILL_CHUNK", "KYOJIN_MLX_CHUNK", "KYOJIN_MLX_CACHE_GB",
       "KYOJIN_TOKENIZER_DIR", "KYOJIN_KV_DISK_OFF", "KYOJIN_KV_DISK", "KYOJIN_KV_DISK_GIB", "KYOJIN_KV_DISK_BLOCK", "KYOJIN_SLOT_SAVE_PATH",
       "KYOJIN_ADMIN_FLAGS", "KYOJIN_PC_EXACT", "KYOJIN_KV_BITS", "KYOJIN_NATIVE_ONLY",
       "KYOJIN_SPEC_POLICY", "KYOJIN_TQ", "KYOJIN_CED", "KYOJIN_CED_TAIL", "KYOJIN_DSPARK_CONF", "KYOJIN_SPEC_LOOKUP_MIN_MATCH", "KYOJIN_MTP_DIR")


class Stop(Exception):
    pass


@pytest.fixture
def run_main(monkeypatch, tmp_path):
    """main() on the MLX path, stopped where the pack would load (load_meta): returns the parsed args; a refused flag raises SystemExit"""
    from kyojin_core.server import __main__ as M
    import kyojin_core.server.mlx_engine as ME
    from kyojin_core.server import mlx_meta
    import os
    saved = dict(os.environ)                       # main() writes the env knobs into os.environ: put the environment back after each test
    for e in ENV:
        monkeypatch.delenv(e, raising=False)
    seen = {}

    def stop(*a, **k):
        raise Stop
    monkeypatch.setattr(mlx_meta, "load_meta", stop)
    orig = M.main_mlx

    def capture(a):
        seen["a"] = a
        return orig(a)
    monkeypatch.setattr(M, "main_mlx", capture)
    (tmp_path / "tpl.jinja").write_text("{{ messages }}")
    monkeypatch.chdir(tmp_path)

    def run(*argv):
        with pytest.raises(Stop):
            M.main(["--model", ".", "--device", "mlx", *argv])
        return seen["a"]
    yield run
    os.environ.clear()
    os.environ.update(saved)


def argv_for(flag):
    if flag in SWITCHES:
        return [flag]
    return [flag, VALUE.get(flag, "2")]


@pytest.mark.parametrize("flag", sorted(set(V1_FLAGS)))
def test_every_v1_flag_maps_or_is_refused_naming_the_v2_way(run_main, capsys, flag):
    try:
        run_main(*argv_for(flag))
    except SystemExit as e:
        assert e.code != 2, f"{flag}: argparse does not know it"                     # 2 = 'unrecognized arguments' / a bad value
        msg = str(e.code)
        assert flag in V.REFUSED or V.ROWS[flag][0] == "kvwin", f"{flag} was refused: {msg}"   # only the REFUSE rows (and --kvwin on MLX) stop the server
        assert flag in msg and "V2" in msg and len(msg) > len(flag) + 40, msg       # names the flag and the V2 way
        return
    assert flag not in V.REFUSED or V.ROWS[flag][0] == "kvwin", f"{flag} should be refused"
    if flag in V.ROWS and V.ROWS[flag][0] == "accept":
        assert f"{flag}" in capsys.readouterr().out and "accepted, no effect" in V.apply(argparse_ns(flag), {})[0]   # one notice line


def argparse_ns(flag):
    import argparse
    ap = argparse.ArgumentParser()
    V.add_args(ap)
    ap.add_argument("--device", default="mlx")
    return ap.parse_args(argv_for(flag))


def test_the_refusals_are_the_rule(run_main):
    assert V.REFUSED == {"--drafter", "--loader", "--engine-opt"}


def test_aliases_reach_the_v2_fields(run_main):
    a = run_main("--sessions", "4", "--max-ctx", "8192", "--family", "glm", "--reasoning-effort", "high", "--default-max-new", "512")
    assert (a.slots, a.ctx, a.arch, a.default_reasoning_effort, a.default_max_tokens) == (4, 8192, "glm", "high", 512)
    a = run_main("--sessions", "4", "--slots", "2", "--max-ctx", "8192", "-c", "4096")          # the V2 spelling wins over its V1 alias
    assert (a.slots, a.ctx) == (2, 4096)


def test_env_knobs(run_main):
    import os
    run_main("--num-draft", "3", "--prefill-chunk", "512", "--cache-limit-mb", "2048", "--no-kv-disk", "--admin-knobs", "--tokenizer", "tk",
             "--draft-policy", "mix", "--no-dynamic-draft", "--draft-conf", "0.6", "--ced-tail", "exact", "--no-ced")
    got = {e: os.environ.get(e) for e in ENV if os.environ.get(e) is not None}
    assert got == {"KYOJIN_SPEC_DEPTH": "3", "KYOJIN_PREFILL_CHUNK": "512", "KYOJIN_MLX_CHUNK": "512", "KYOJIN_MLX_CACHE_GB": "2.0",
                   "KYOJIN_ADMIN_FLAGS": "1", "KYOJIN_TOKENIZER_DIR": "tk", "KYOJIN_KV_DISK_OFF": "1", "KYOJIN_SPEC_LOOKUP": "1", "KYOJIN_SPEC_POLICY": "0",
                   "KYOJIN_DSPARK_CONF": "0.6", "KYOJIN_CED_TAIL": "exact", "KYOJIN_CED": "0"}


def ns(*argv, device="mlx"):
    import argparse
    ap = argparse.ArgumentParser()
    V.add_args(ap)
    ap.add_argument("--device", default=device)
    ap.add_argument("--k-bits", type=int, default=None)
    ap.add_argument("--v-bits", type=int, default=None)
    return ap.parse_args(list(argv))


@pytest.mark.parametrize("argv,device,env,bits", [
    (["--kv-mode", "tq"], "mlx", {"KYOJIN_TQ": "6:6:4:256"}, (None, None)),
    (["--kv-mode", "tq", "--cache-bits", "5", "--tq-sink", "8", "--tq-window", "512"], "mlx", {"KYOJIN_TQ": "5:5:8:512"}, (None, None)),
    (["--kv-mode", "tq"], "cuda", {"KYOJIN_TQ": "6:6:4:256"}, (None, None)),
    (["--kv-mode", "tq", "--k-bits", "4", "--v-bits", "5"], "cuda", {"KYOJIN_TQ": "4:5:4:256"}, (None, None)),
    (["--kv-mode", "tq", "--k-bits", "4", "--v-bits", "5"], "rocm", {"KYOJIN_TQ": "4:5:4:256"}, (None, None)),
    (["--kv-mode", "fp16"], "cuda", {}, (16, 16)),
    (["--kv-mode", "q8"], "cuda", {}, (8, 8)),
    (["--kv-mode", "q4"], "mlx", {}, (4, 4)),
    (["--kv-mode", "quant", "--cache-bits", "6"], "cuda", {}, (6, 6)),
    (["--kv-mode", "default"], "cuda", {}, (None, None)),
    (["--tq-sink", "8"], "cuda", {}, (None, None)),
])
def test_kv_mode_maps(argv, device, env, bits):
    a, e = ns(*argv, device=device), {}
    notes = V.apply(a, e)
    assert e == env and (a.k_bits, a.v_bits) == bits and notes


@pytest.mark.parametrize("argv,device,msg", [
    (["--kv-mode", "tq"], "cpu", "TurboQuant .KYOJIN_TQ. is a KV cache of --device mlx / cuda / rocm / hip"),
    (["--kv-mode", "quant"], "cuda", "give the bits"),
    (["--kv-mode", "q3"], "mlx", "valid values"),
    (["--kv-mode", "paged"], "mlx", "valid values: default, fp16"),
    (["--ced"], "cuda", "CED prefill is an engine path of --device mlx "),
])
def test_unmapped_values_are_refused_naming_the_valid_ones(argv, device, msg):
    with pytest.raises(SystemExit, match=msg):
        V.apply(ns(*argv, device=device), {})


def test_device_notices_and_print_config():
    e = {}
    notes = V.apply(ns("--draft-conf", "0.5", "--no-ced", "--ced-tail", "64", device="cuda"), e)
    assert e == {"KYOJIN_DSPARK_CONF": "0.5"} and len(notes) == 3 and sum("no effect" in n for n in notes) == 2     # the draft head is one class for every engine
    e = {"KYOJIN_X": "1", "HOME": "/h"}
    a = ns("--ngram", "5", "--print-config", device="mlx")
    notes = V.apply(a, e)
    assert e["KYOJIN_SPEC_LOOKUP"] == "1" and e["KYOJIN_SPEC_LOOKUP_MIN_MATCH"] == "5"
    cfg = json.loads(notes[-1].split("effective setup: ", 1)[1])
    assert cfg["env"] == {"KYOJIN_SPEC_LOOKUP": "1", "KYOJIN_SPEC_LOOKUP_MIN_MATCH": "5", "KYOJIN_X": "1"} and cfg["args"]["device"] == "mlx"
    assert V.apply(ns("--ngram", "0"), e) and e["KYOJIN_SPEC_LOOKUP"] == "0"


def test_metrics_sessions_help():
    from kyojin_core.server import metrics
    assert ("kyojin:sessions", "gauge", "Sessions (slots) the server can run at once") in metrics.METRICS


def test_depth_zero_turns_speculation_off(run_main):
    import os
    run_main("--mtp-depth", "0")
    assert os.environ.get("KYOJIN_SPEC") == "0" and os.environ.get("KYOJIN_SPEC_DEPTH") is None
    with pytest.raises(SystemExit, match="--num-draft -1"):
        run_main("--num-draft", "-1")


@pytest.mark.parametrize("argv,kv", [(["--cache-bits", "8"], "8,8"), (["--cache-bits", "0"], "16"), (["--kv", "6,6"], "6,6"),
                                     (["--kv", "16"], "16"), (["--cache-bits", "8", "--k-bits", "4"], "4,4")])
def test_cache_bits_reach_kyojin_kv_bits(run_main, argv, kv):
    import os
    run_main(*argv)
    assert os.environ["KYOJIN_KV_BITS"] == kv


def test_thinking_switches(run_main):
    assert run_main("--default-thinking", "off").no_thinking is True
    assert run_main("--thinking", "on").no_thinking is False
    with pytest.raises(SystemExit, match="on or off"):
        run_main("--thinking", "maybe")


def test_dflash_policy_needs_the_drafter_dir(run_main):
    with pytest.raises(SystemExit) as e:
        run_main("--draft-policy", "dflash")
    assert "--dflash-dir" in str(e.value)
    with pytest.raises(SystemExit, match="mix, mtp or dflash"):
        run_main("--draft-policy", "bogus")


def test_dflash_dir_reaches_the_block_drafter_binder(run_main, monkeypatch):
    import os
    monkeypatch.delenv("KYOJIN_DRAFT_DIR", raising=False)
    run_main("--draft-policy", "dflash", "--dflash-dir", "/x/drafter")
    assert os.environ["KYOJIN_DRAFT_DIR"] == "/x/drafter"
    run_main("--dflash-dir", "/x/drafter", "--no-dflash")
    assert "KYOJIN_DRAFT_DIR" not in os.environ


def test_ndt_caps_the_depth_and_dflash_adapt_sets_the_policy(run_main):
    import os
    run_main("--ndt", "5", "--dflash-adapt", "off")
    assert (os.environ.get("KYOJIN_SPEC_DEPTH"), os.environ.get("KYOJIN_SPEC_POLICY")) == ("5", "0")
    run_main("--ndt", "0", "--dflash-adapt", "on")
    assert (os.environ.get("KYOJIN_SPEC"), os.environ.get("KYOJIN_SPEC_POLICY")) == ("0", "1")
    with pytest.raises(SystemExit, match="on or off"):
        run_main("--dflash-adapt", "maybe")


def test_ngram_flag_drafts_lookup_only_with_its_min_match(monkeypatch):
    """--ngram N (V1 Flint) = the weight-free lookup drafter: with KYOJIN_SPEC_LOOKUP=1 and no head, the drafter copies only on a >= N-token match"""
    from kyojin_core.spec.lookup_mix import LookupMixDrafter
    monkeypatch.setenv("KYOJIN_SPEC_LOOKUP_MIN_MATCH", "6")
    d = LookupMixDrafter(None, min_draft=1)
    d.reset([1, 2, 3, 4, 5, 9, 8, 7, 1, 2, 3, 4, 5])           # suffix match of 5 tokens: below 6, no copy
    assert d.propose(4) == []
    d.reset([1, 2, 3, 4, 5, 6, 9, 8, 7, 1, 2, 3, 4, 5, 6])     # 6 tokens: copy what followed
    assert d.propose(3) == [9, 8, 7]


@pytest.mark.parametrize("flag", ["--gguf-mtp", "--mtp-head"])
def test_side_mtp_dir_flags_reach_kyojin_mtp_dir(run_main, flag):
    import os
    run_main(flag, "/packs/q35/mtp")
    assert os.environ.get("KYOJIN_MTP_DIR") == "/packs/q35/mtp"


def test_refused_flag_stops_before_the_pack_loads(run_main):
    with pytest.raises(SystemExit) as e:
        run_main("--loader", "exl3")
    assert "--loader exl3: not supported in V2" in str(e.value)


# ---------------------------------------------------------------------------- --default-max-tokens (V2 knob of V1 --default-max-tokens)
def test_default_max_tokens_caps_a_request_without_one(monkeypatch):
    from kyojin_core.server import sampling_defaults as SD
    import argparse
    monkeypatch.setattr(H, "EVENT_POLL_S", 0.1)
    ap = argparse.ArgumentParser()
    SD.add_args(ap)
    d = SD.from_args(ap.parse_args(["--default-max-tokens", "3"]))
    assert d == {"temperature": 0.0, "max_tokens": 3} and SD.check(d) is None
    assert "positive" in SD.check({"temperature": 0.0, "max_tokens": 0})
    eng = FakeEngine(reply="Hello world")
    app = App(eng, ByteTok(), FakeFamily(), "m", defaults=d, stop_ids={0}, log=lambda *a: None)
    s = make_server(app, "127.0.0.1", 0)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{s.server_address[1]}/v1/chat/completions"
    try:
        for body, want in (({}, 3), ({"max_tokens": 5}, 5)):
            req = urllib.request.Request(url, data=json.dumps({"messages": [{"role": "user", "content": "x"}], **body}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                assert json.loads(r.read())["usage"]["completion_tokens"] == want
            assert eng.submitted[-1]["limit"] == want
    finally:
        s.shutdown()
        s.server_close()
    assert App(eng, ByteTok(), FakeFamily(), "m", defaults={"temperature": 0.0}).max_tokens({}) is None     # no flag: the room left (F4)


# ---------------------------------------------------------------------------- --chat-template
def _mlx_to_app(monkeypatch, family_id):
    from kyojin_core import server as S
    import kyojin_core.server.mlx_engine as ME
    from kyojin_core.server import mlx_meta
    seen = {}

    class Meta(_MetaBase):
        family, tokenizer, tok_dir, cfg, eos, model_type = family_id, None, ".", {}, (), "x"

    class Eng:
        load_error = None
        ready = threading.Event()

        def start(self):
            self.ready.set()

    def fake_app(*a, **kw):
        seen["fam"] = a[2]
        raise Stop
    monkeypatch.setattr(mlx_meta, "load_meta", lambda *a, **k: Meta())
    monkeypatch.setattr(ME.MlxEngine, "from_pack", classmethod(lambda cls, *a, **k: Eng()))
    monkeypatch.setattr(S, "App", fake_app)
    return seen


def test_chat_template_file_is_the_rendered_template(monkeypatch, tmp_path):
    from kyojin_core.server import __main__ as M
    seen = _mlx_to_app(monkeypatch, "glm")
    tpl = tmp_path / "t.jinja"
    tpl.write_text("{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}")
    with pytest.raises(Stop):
        M.main(["--model", ".", "--device", "mlx", "--no-warmup", "--chat-template", str(tpl)])
    assert seen["fam"].render({"messages": [{"role": "user", "content": "hi"}]}).prompt.startswith("[user]hi")


def test_chat_template_on_a_code_rendered_family_is_refused(monkeypatch, tmp_path):
    from kyojin_core.server import __main__ as M
    _mlx_to_app(monkeypatch, "ds41")
    tpl = tmp_path / "t.jinja"
    tpl.write_text("{{ messages }}")
    with pytest.raises(SystemExit, match="renders its prompt in code"):
        M.main(["--model", ".", "--device", "mlx", "--no-warmup", "--chat-template", str(tpl)])
    with pytest.raises(SystemExit, match="--chat-template /nope"):
        M.main(["--model", ".", "--device", "mlx", "--chat-template", "/nope/t.jinja"])


def test_disk_flags_reach_the_tier_knobs(run_main):
    import os
    run_main("--kv-disk", "/d", "--kv-disk-gib", "12.5", "--kv-disk-block", "4096", "--slot-save-path", "/s", "--no-kv-disk")
    assert (os.environ.get("KYOJIN_KV_DISK"), os.environ.get("KYOJIN_KV_DISK_GIB"), os.environ.get("KYOJIN_KV_DISK_BLOCK"),
            os.environ.get("KYOJIN_SLOT_SAVE_PATH"), os.environ.get("KYOJIN_KV_DISK_OFF")) == ("/d", "12.5", "4096", "/s", None)
    for bad in (("--kv-disk-gib", "lots"), ("--kv-disk-block", "-1")):
        with pytest.raises(SystemExit, match=bad[0]):
            run_main(*bad)


def test_no_spec_gate_sets_the_gate_envs():
    """--no-spec-gate is not a no-op: always draft (cold-start gate, break-even cooldown and the measured-rate off switch all off)"""
    notes = V.apply(argparse_ns("--no-spec-gate"), {})
    env = {}
    V.apply(argparse_ns("--no-spec-gate"), env)
    assert env["KYOJIN_SPEC_GATE"] == "0", (env, notes)
