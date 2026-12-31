"""Continuous batching on CPU: BatchGraphEngine (N requests in one batched step per tick, join / leave per step, handoff from the single-session path) behind the real HTTP server, toy executor."""
import json
import threading
import time
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from kyojin_core.backend import BackendHooks
from kyojin_core.server import App, make_server  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from tests.server.fakes import ByteTok, FakeFamily, TextParser  # noqa: E402
from tests.server.test_graph_engine import ToyEx, ToyPool, call, ref_text, sse_text  # noqa: E402


@pytest.fixture(autouse=True)
def _keep_two(monkeypatch):
    """these tests pin the historical two kept sessions; the slots-wide default has its own tests (test_pc_keep_default_*)"""
    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")
    yield
    from kyojin_core.engine import sched
    sched._KEEP_DEFAULT[0] = 2


class BPool(ToyPool):
    def __init__(self, slots, delay=0.0):
        super().__init__()
        self.max_sessions, self.delay = slots + 1, delay
        self.run = self._run
        self.batches, self.mixed = [], []

    def open(self):
        sid = super().open()
        ex, d, run = self.sess[sid]["ex"], self.delay, self.sess[sid]["ex"].run

        def slow(*a, **k):                                             # a step takes time: requests really overlap (also inside GraphSpec.generate)
            if d:
                time.sleep(d)
            return run(*a, **k)
        ex.run = slow
        return sid

    def _run(self, ex, ids, p0):
        return ex.run(torch.tensor(ids), torch.arange(p0, p0 + len(ids)))["logits"][-1]

    def step_mixed(self, items):                                       # toy: per session, same contract as SessionPool.step_mixed
        self.mixed.append([len(ids) for _, ids, _ in items])
        out = {}
        for sid, ids, want in items:
            s = self.sess[sid]
            lg = s["ex"].run(torch.tensor(ids), torch.arange(s["pos"], s["pos"] + len(ids)))["logits"][-1]
            s["pos"] += len(ids)
            if want:
                out[sid] = lg
        return out

    def decode_batch(self, nxt):                                       # the toy executor is per session: one row each, same contract as SessionPool.decode_batch
        self.batches.append(len(nxt))
        return self.decode_round(nxt)


@pytest.fixture
def serve():
    made = []

    def build(slots=8, delay=0.0):
        eng = BatchGraphEngine(BPool(slots, delay), ctx=512, slots=slots, log=lambda *a: None)
        eng.start()
        app = App(eng, ByteTok(), FakeFamily(), "toy", defaults={"temperature": 0.0}, stop_ids={1})
        s = make_server(app, "127.0.0.1", 0)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        made.append((s, eng))
        return eng, f"http://127.0.0.1:{s.server_address[1]}"
    yield build
    for s, eng in made:
        s.shutdown()
        s.server_close()
        eng.stop()


def body(c, n=30, **kw):
    return {"messages": [{"role": "user", "content": c}], "max_tokens": n, **kw}


def text(raw):
    return json.loads(raw)["choices"][0]["message"]["content"]


def test_8_concurrent_requests_equal_solo(serve):
    eng, url = serve(8, delay=0.002)
    prompts = ["go", "ab", "xyz", "hello", "q", "kyojin", "7", "zz top"]
    ns = [30, 12, 40, 25, 8, 33, 20, 17]
    got = {}

    def one(i):
        c, raw = call(url + "/v1/chat/completions", body(prompts[i], ns[i]))
        got[i] = (c, text(raw))
    ts = [threading.Thread(target=one, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    for i in range(8):
        assert got[i] == (200, ref_text(prompts[i] + "\nA:", ns[i])), i
    assert max(eng.pool.batches) > 1                                    # really decoded together
    assert set(eng.pool.sess) <= {eng.sid} | {e[0] for e in eng.kept} and len(eng.kept) <= 2   # the rest was closed: KV freed (kept ones wait for the next turn)


def test_lone_lane_decodes_on_graph_spec_then_joins_the_batch(serve, monkeypatch):
    monkeypatch.setenv("KYOJIN_SPEC", "1")
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)                   # two requests alive are enough to batch
    eng, url = serve(4, delay=0.004)
    got = {}
    queued, started, rounds = threading.Event(), threading.Event(), [0]
    from kyojin_core.spec.graph_spec import GraphSpec
    inner = GraphSpec.resume

    def gated(self, hist, n_new, *a, emit=None, **k):                    # a's 6th emitted token: wait until b is queued, so b always arrives mid-way
        def em(toks):
            rounds[0] += len(toks)
            if not queued.is_set() and rounds[0] >= 6:
                started.set()
                queued.wait(10)
            return emit(toks)
        return inner(self, hist, n_new, *a, emit=em, **k)
    monkeypatch.setattr(GraphSpec, "resume", gated)

    def one(k, c, n):
        got[k] = text(call(url + "/v1/chat/completions", body(c, n))[1])
    a = threading.Thread(target=one, args=("a", "go", 60)); a.start()
    assert started.wait(20), dict(eng.stats)
    b = threading.Thread(target=one, args=("b", "xyz", 30)); b.start()
    for _ in range(4000):
        if eng.q:
            break
        time.sleep(0.001)
    queued.set()
    a.join(30); b.join(30)
    assert got["a"] == ref_text("go\nA:", 60) and got["b"] == ref_text("xyz\nA:", 30)
    assert eng.stats.get("lone_gs_runs", 0) >= 1 and eng.stats["handoff"] == 0 and max(eng.pool.batches) > 1


def test_cancel_and_stream_in_batch(serve):
    eng, url = serve(4, delay=0.003)
    out = {}

    def stream():
        c, raw = call(url + "/v1/chat/completions", body("ab", 25, stream=True))
        out["s"] = (c, sse_text(raw)[0])
    t = threading.Thread(target=stream); t.start()
    c, raw = call(url + "/v1/chat/completions", body("go", 20))
    t.join(30)
    assert c == 200 and text(raw) == ref_text("go\nA:", 20)
    assert out["s"] == (200, ref_text("ab\nA:", 25))
    assert eng.status()["sessions"] == 0


def test_sampled_in_batch_equals_solo_sampled(serve):
    eng, url = serve(4, delay=0.002)
    b = body("go", 24, temperature=0.8, seed=7)
    solo = text(call(url + "/v1/chat/completions", b)[1])
    got = {}

    def one(k, bb):
        got[k] = text(call(url + "/v1/chat/completions", bb)[1])
    ts = [threading.Thread(target=one, args=("s", b)), threading.Thread(target=one, args=("g", body("ab", 24)))]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert got["s"] == solo and got["g"] == ref_text("ab\nA:", 24)


def test_write_while_reading_mixed_steps(serve, monkeypatch):
    """4 users decoding while a long prompt arrives: the prompt is read in slices INSIDE their decode steps; every output == solo"""
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 40)
    monkeypatch.setattr("kyojin_core.engine.scheduler.PASS_GAP_S", 0.0)
    eng, url = serve(8, delay=0.003)
    got = {}

    def one(k, c, n):
        got[k] = text(call(url + "/v1/chat/completions", body(c, n))[1])
    ts = [threading.Thread(target=one, args=(i, p, 60)) for i, p in enumerate(["go", "ab", "xyz", "hello"])]
    [t.start() for t in ts]
    time.sleep(0.12)
    long_p = "long prompt " * 40                                          # ~480 byte tokens: 13 slices of ~36 rows
    t5 = threading.Thread(target=one, args=("L", long_p, 20)); t5.start()
    [t.join(30) for t in ts]; t5.join(30)
    for i, p in enumerate(["go", "ab", "xyz", "hello"]):
        assert got[i] == ref_text(p + "\nA:", 60), i
    assert got["L"] == ref_text(long_p + "\nA:", 20)
    mixed = [m for m in eng.pool.mixed if len(m) > 1]
    assert mixed and max(sum(m) for m in mixed) <= 40 + 4                  # decode rows + slice stay under the budget
    assert eng.stats["mixed_steps"] >= 5


def test_long_read_leaves_rounds_to_the_writers(serve, monkeypatch):
    """a prompt of several passes waits between them while the 4 writers decode alone. Same text"""
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 40)
    monkeypatch.setattr("kyojin_core.engine.scheduler.PASS_GAP_S", 0.0)                # the passes stay at 40 rows
    eng, url = serve(8, delay=0.003)
    ran, got = [], {}
    for name in ("step_mixed", "decode_batch"):
        def logged(x, run=getattr(eng.pool, name), name=name):
            ran.append((name, max((len(i[1]) for i in x), default=0) if name == "step_mixed" else 1))
            return run(x)
        monkeypatch.setattr(eng.pool, name, logged)

    def one(k, c, n):
        got[k] = text(call(url + "/v1/chat/completions", body(c, n))[1])
    ts = [threading.Thread(target=one, args=(i, p, 90)) for i, p in enumerate(["go", "ab", "xyz", "hello"])]
    [t.start() for t in ts]
    time.sleep(0.12)
    long_p = "long prompt " * 30
    t5 = threading.Thread(target=one, args=("L", long_p, 20)); t5.start()
    [t.join(30) for t in ts]; t5.join(30)
    for i, p in enumerate(["go", "ab", "xyz", "hello"]):
        assert got[i] == ref_text(p + "\nA:", 90), i
    assert got["L"] == ref_text(long_p + "\nA:", 20)
    at = [i for i, (name, rows) in enumerate(ran) if name == "step_mixed" and rows > 20]     # the slices of the long prompt
    rounds = sum(name == "decode_batch" for name, _ in ran[at[1]:at[-1]])
    assert len(at) >= 6
    assert rounds >= len(at) - 2, ran


def test_budget_zero_keeps_alternating(serve, monkeypatch):
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 0)
    eng, url = serve(4, delay=0.002)
    got = {}

    def one(k, c, n):
        got[k] = text(call(url + "/v1/chat/completions", body(c, n))[1])
    ts = [threading.Thread(target=one, args=(i, p, 30)) for i, p in enumerate(["go", "ab"])]
    [t.start() for t in ts]
    time.sleep(0.05)
    t3 = threading.Thread(target=one, args=("c", "xyz" * 30, 10)); t3.start()
    [t.join(30) for t in ts]; t3.join(30)
    assert got[0] == ref_text("go\nA:", 30) and got["c"] == ref_text("xyz" * 30 + "\nA:", 10)
    assert not eng.pool.mixed and eng.stats["mixed_steps"] == 0


def cached(raw):
    return json.loads(raw)["usage"]["prompt_tokens_details"]["cached_tokens"]


def test_prefix_reuse_next_turn_reads_only_the_new_tokens(serve):
    """turn 2 starts with turn 1's prompt: the kept session rewinds to the common prefix and prefills only the rest; output == solo, cached_tokens reported"""
    eng, url = serve(4)
    base = "c" * 400
    c1, r1 = call(url + "/v1/chat/completions", body(base, 10))
    assert c1 == 200 and cached(r1) == 0
    c2, r2 = call(url + "/v1/chat/completions", body(base + "zz", 12))
    assert c2 == 200 and text(r2) == ref_text(base + "zz\nA:", 12)
    assert eng.stats["pc_hit"] == 1
    assert cached(r2) >= 395                                            # the 400-token base prompt was not read again


def test_prefix_reuse_unrelated_prompt_and_kill_flag(serve, monkeypatch):
    eng, url = serve(4)
    call(url + "/v1/chat/completions", body("c" * 400, 6))
    c, r = call(url + "/v1/chat/completions", body("d" * 400, 6))
    assert c == 200 and text(r) == ref_text("d" * 400 + "\nA:", 6) and eng.stats["pc_hit"] == 0
    monkeypatch.setenv("KYOJIN_PC_KEEP", "0")
    eng2, url2 = serve(4)
    call(url2 + "/v1/chat/completions", body("e" * 400, 6))
    c, r = call(url2 + "/v1/chat/completions", body("e" * 400 + "q", 6))
    assert c == 200 and text(r) == ref_text("e" * 400 + "q\nA:", 6) and eng2.stats["pc_hit"] == 0 and not eng2.kept


def test_two_clients_below_batch_min_run_one_after_the_other(serve, monkeypatch):
    """KYOJIN_BATCH_MIN=3: 2 concurrent requests each equal to greedy; 3 batch"""
    monkeypatch.setenv("KYOJIN_BATCH_MIN", "3")
    eng, url = serve(8, delay=0.003)
    got = {}

    def one(k, c, n):
        got[k] = text(call(url + "/v1/chat/completions", body(c, n))[1])
    ts = [threading.Thread(target=one, args=(i, p, 20)) for i, p in enumerate(["go", "ab"])]
    [t.start() for t in ts]; [t.join(30) for t in ts]
    assert got[0] == ref_text("go\nA:", 20) and got[1] == ref_text("ab\nA:", 20)
    ts = [threading.Thread(target=one, args=(i, p, 20)) for i, p in enumerate(["go", "ab", "xyz"])]
    [t.start() for t in ts]; [t.join(30) for t in ts]
    assert got[2] == ref_text("xyz\nA:", 20) and eng.pool.batches


def test_one_slot_serves_every_request_alone_on_the_spec_path(serve):
    """slots=1 (the single-session server): a queue at or above batch_min() never batches nor hands off; requests run FIFO on the
    speculative single-session path, each equal to greedy"""
    eng, url = serve(1, delay=0.003)
    got = {}

    def one(k, c, n):
        got[k] = text(call(url + "/v1/chat/completions", body(c, n))[1])
    ps = ["go", "ab", "xyz", "q"]
    ts = [threading.Thread(target=one, args=(i, p, 20)) for i, p in enumerate(ps)]
    [t.start() for t in ts]; [t.join(30) for t in ts]
    assert all(got[i] == ref_text(p + "\nA:", 20) for i, p in enumerate(ps))
    assert not eng.pool.batches and not eng.pool.mixed and eng.stats["handoff"] == 0 and not eng.act
    assert eng.status()["slots"] == 1


def test_lone_request_short_prefix_hit_is_taken_when_nothing_drafts(serve, monkeypatch):
    """a lone request whose kept-session match covers < 0.5 of its prompt: the single session has no drafter to lose, its rows are not read again"""
    monkeypatch.setenv("KYOJIN_PC_MIN", "100")
    eng, url = serve(4)
    call(url + "/v1/chat/completions", body("c" * 400, 6))
    p2 = "c" * 150 + "x" * 300
    c, r = call(url + "/v1/chat/completions", body(p2, 8))
    assert c == 200 and text(r) == ref_text(p2 + "\nA:", 8) and eng.stats["pc_hit"] == 1 and cached(r) >= 150


def test_4_concurrent_long_prompts_pack_multi_prefill_under_budget(serve, monkeypatch):
    """4 concurrent long prompts pack into multi-prefill step_mixed ticks bounded by KYOJIN_PREFILL_BUDGET; exact parity == solo.
    First come first served: a tick packs the next lane behind the one whose prompt ends."""
    monkeypatch.setenv("KYOJIN_PREFILL_BUDGET", "128")
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 128)
    eng, url = serve(8, delay=0.002)
    prompts = [f"p{i} " * 120 for i in range(4)]
    got = {}

    def one(i):
        c, raw = call(url + "/v1/chat/completions", body(prompts[i], 16))
        got[i] = (c, text(raw))

    ts = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    for i in range(4):
        assert got[i] == (200, ref_text(prompts[i] + "\nA:", 16)), i
    assert eng.stats["multi_prefill_steps"] >= 1
    assert eng.pool.mixed and max(sum(m) for m in eng.pool.mixed) <= 128 + 4


def test_lone_prefill_meets_company_mid_prompt(serve, monkeypatch):
    """A lone lane prefilling a long prompt meets company mid-prefill: both finish, each equal to greedy."""
    monkeypatch.setenv("KYOJIN_PREFILL_CHUNK", "64")
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 2)
    monkeypatch.setenv("KYOJIN_PREFILL_BUDGET", "128")
    eng, url = serve(4, delay=0.02)
    p1 = "alpha " * 60
    p2 = "beta " * 60
    got = {}
    first_chunk_started = threading.Event()
    orig_open = eng.pool.open

    # Fire request b deterministically right as request a enters its first prefill chunk
    s_ex = eng.pool.sess[eng.sid]["ex"]
    orig_run = s_ex.run

    def hook_run(*a, **k):
        first_chunk_started.set()
        return orig_run(*a, **k)

    s_ex.run = hook_run

    def one(k, p, n):
        c, raw = call(url + "/v1/chat/completions", body(p, n))
        got[k] = (c, text(raw))

    t1 = threading.Thread(target=one, args=("a", p1, 16))
    t1.start()
    assert first_chunk_started.wait(timeout=10)
    t2 = threading.Thread(target=one, args=("b", p2, 16))
    t2.start()
    t1.join(30); t2.join(30)
    assert got["a"] == (200, ref_text(p1 + "\nA:", 16))
    assert got["b"] == (200, ref_text(p2 + "\nA:", 16))
    assert eng.stats["multi_prefill_steps"] >= 1


def test_session_pool_step_mixed_empty_want(monkeypatch):
    """SessionPool.step_mixed with all want_logits=False passes >= 1 head_idx row to run_batch, advances pos, and returns {}."""
    from kyojin_core.graph import batch as gbatch
    from kyojin_core.graph.sessions import SessionPool

    seen = {}

    def fake_run_batch(execs, *, seg_lens, head_idx, tokens, pos, reads):
        seen["seg_lens"], seen["reads"] = list(seg_lens), reads
        seen["head_idx"] = list(head_idx)
        return {"logits": torch.zeros(len(head_idx), 16)}

    monkeypatch.setattr(gbatch, "run_batch", fake_run_batch)
    pool = SessionPool(None, None, None, None, max_ctx=256, max_sessions=4)
    pool.dev = "cpu"
    pool.sess[1] = {"ex": SimpleNamespace(), "pos": 0, "logits": None}
    pool.sess[2] = {"ex": SimpleNamespace(), "pos": 10, "logits": None}

    out = pool.step_mixed([(1, [1, 2, 3, 4], False), (2, [5, 6, 7], False)])
    assert out == {}
    assert pool.sess[1]["pos"] == 4
    assert pool.sess[2]["pos"] == 13
    assert seen["seg_lens"] == [4, 3] and seen["reads"] is True
    assert len(seen["head_idx"]) == 1 and seen["head_idx"] == [6]


def test_batch_engine_solo_marks_prefix_for_recurrent_reuse(serve, monkeypatch):
    """Turn 1 on BatchGraphEngine._solo calls mark_prefix at turn-cut / prompt-end so Turn 2 reuses the prompt prefix on non-rewindable states."""
    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")
    monkeypatch.setenv("KYOJIN_PC_MIN", "4")
    eng, url = serve(4)
    # Force rewind_states to return False (simulates recurrent GDN/SWA states) so reuse MUST come from mark_prefix psnap.
    from kyojin_core.spec import state_iface
    monkeypatch.setattr(state_iface, "rewind_states", lambda *a, **k: False)

    p1 = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    c1, raw1 = call(url + "/v1/chat/completions", body(p1, 8))
    assert c1 == 200
    assert eng.pool.sess[eng.sid].get("psnap") is not None

    # Turn 2 extends Turn 1 prompt via /v1/completions or multi-turn chat (diverges after Turn 1 prompt end, without Turn 1's generated tokens)
    c2, raw2 = call(url + "/v1/completions", {"model": "m", "prompt": p1 + "\nA: different continuation", "max_tokens": 8, "temperature": 0.0})
    assert c2 == 200
    d2 = json.loads(raw2)
    cached = d2["usage"]["prompt_tokens_details"]["cached_tokens"]
    assert cached >= 50, f"Expected prompt-end psnap reuse, got cached={cached}"
    assert eng.stats["pc_hit"] >= 1


def test_batch_engine_turn_cuts_and_regenerate_turn3(serve, monkeypatch):
    """Turn-boundary cuts snapshot before the assistant suffix, survive a Turn 2 regenerate (cut == cached), and still hit on Turn 3."""
    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")
    monkeypatch.setenv("KYOJIN_PC_MIN", "4")
    eng, url = serve(4)
    from kyojin_core.spec import state_iface
    monkeypatch.setattr(state_iface, "rewind_states", lambda *a, **k: False)

    # Submit directly with cuts to exercise mark_at/on_mark and cut == cached -> Turn 3 reuse
    p1 = list(range(10, 60))               # 50 tokens; cut at 45 (5-token assistant opener suffix)
    h1 = eng.submit(p1, max_new=6, cuts=(45,))
    ev1 = []
    while True:
        e = h1.events.get(timeout=10)
        ev1.append(e)
        if e[0] == "done":
            break
    assert ev1[-1][2]["cached_tokens"] == 0
    ps1 = eng.pool.sess[eng.sid].get("psnap")
    assert ps1 is not None and ps1[0] == p1[:45]

    # Turn 2: regenerate exact same prompt (cached == cut == 45) — must NOT overwrite psnap(45) with prompt-end(50)!
    h2 = eng.submit(p1, max_new=6, cuts=(45,))
    ev2 = []
    while True:
        e = h2.events.get(timeout=10)
        ev2.append(e)
        if e[0] == "done":
            break
    assert ev2[-1][2]["cached_tokens"] == 45
    ps2 = eng.pool.sess[eng.sid].get("psnap")
    assert ps2 is not None and ps2[0] == p1[:45]

    # Turn 3: diverges right after cut=45 (e.g. Qwen <think>\n -> <think>\n\n BPE merge) — must still hit cached=45!
    p3 = p1[:45] + [99, 100, 101, 102, 103, 104]
    h3 = eng.submit(p3, max_new=6, cuts=(49,))
    ev3 = []
    while True:
        e = h3.events.get(timeout=10)
        ev3.append(e)
        if e[0] == "done":
            break
    assert ev3[-1][2]["cached_tokens"] == 45
    ps3 = eng.pool.sess[eng.sid].get("psnap")
    assert ps3 is not None and ps3[0] == p3[:49]


def test_batch_engine_lone_prefix_hit_stays_on_graph_spec(serve, monkeypatch):
    """A lone follow-up request hitting a prefix on self.sid must stay on GraphSpec (no drop to plain decode) when the drafter supports prefix reuse."""
    monkeypatch.setenv("KYOJIN_SPEC", "1")
    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")
    monkeypatch.setenv("KYOJIN_PC_MIN", "4")
    eng, url = serve(4)

    p1 = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    c1, raw1 = call(url + "/v1/completions", {"model": "m", "prompt": p1, "max_tokens": 12, "temperature": 0.0})
    assert c1 == 200
    assert json.loads(raw1)["choices"][0]["text"] == ref_text(p1, 12)

    p2 = p1 + " nu xi omicron"
    h2 = eng.submit([ord(ch) for ch in p2], max_new=12)
    ev2 = []
    while True:
        e = h2.events.get(timeout=10)
        ev2.append(e)
        if e[0] == "done":
            break
    info = ev2[-1][2]
    assert info["cached_tokens"] >= len(p1) - 1
    assert info["spec"] == "GraphSpec", f"Expected GraphSpec on lone prefix hit, got {info}"
    assert eng.stats["pc_hit"] >= 1
    got2 = "".join(chr(e[1]) for e in ev2 if e[0] == "tok")
    assert got2 == ref_text(p2, 12)


def _shared_wave(serve, monkeypatch, n=4):
    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 1)                   # every request on the batch path (the leader is a batch slot)
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 16)                       # small slices: the leader's prompt takes several ticks
    eng, url = serve(n, delay=0.003)
    eng._test_url = url
    inner, t_end = eng._admit, time.time() + 10

    def admit_when_all_queued():                                         # deterministic wave: the first admission waits for the whole wave
        while len(eng.q) < n and not eng.act and time.time() < t_end:
            time.sleep(0.002)
        return inner()
    eng._admit = admit_when_all_queued
    base = "shared system prompt: " + "lorem ipsum dolor sit amet " * 6
    prompts = [base + f"[{i}] answer" for i in range(n)]
    got = {}
    gate = threading.Event()

    def one(i):
        gate.wait(10)
        c, raw = call(url + "/v1/completions", {"model": "m", "prompt": prompts[i], "max_tokens": 12, "temperature": 0.0})
        got[i] = (c, json.loads(raw))
    ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    [t.start() for t in ts]
    gate.set()
    [t.join(30) for t in ts]
    return eng, prompts, got


def test_warm_shared_prefix_wave_is_not_held(serve, monkeypatch):
    """the same wave again (every prompt's shared prefix is in the prefix cache): a follower does not wait for a leader whose own cache hit covers
    the shared point to within pc_min tokens (it finds the same hit now); text equals the solo reference"""
    eng, prompts, got = _shared_wave(serve, monkeypatch)
    url = eng._test_url
    w0 = eng.stats.get("pc_coalesce_wait", 0)
    got2, gate = {}, threading.Event()

    def one(i):
        gate.wait(10)
        c, raw = call(url + "/v1/completions", {"model": "m", "prompt": prompts[i], "max_tokens": 12, "temperature": 0.0})
        got2[i] = (c, json.loads(raw))
    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    [t.start() for t in ts]
    gate.set()
    [t.join(30) for t in ts]
    for i, p in enumerate(prompts):
        c, d = got2[i]
        assert c == 200 and d["choices"][0]["text"] == ref_text(p, 12), i
        assert d["usage"]["prompt_tokens_details"]["cached_tokens"] > 0, i
    assert eng.stats.get("pc_coalesce_wait", 0) == w0


def test_shared_prefix_wave_prefills_the_prefix_once(serve, monkeypatch):
    """concurrent requests sharing a long prefix: the followers wait for the leader to pass the shared point, clone its snapshot there and read only
    their own rest (cached_tokens = the shared length); the text equals the solo reference"""
    eng, prompts, got = _shared_wave(serve, monkeypatch)
    cached = []
    for i, p in enumerate(prompts):
        c, d = got[i]
        assert c == 200 and d["choices"][0]["text"] == ref_text(p, 12), i
        cached.append(d["usage"]["prompt_tokens_details"]["cached_tokens"])
    assert eng.stats.get("pc_coalesce_wait", 0) > 0
    assert sorted(cached)[0] == 0 and all(x >= len(prompts[0]) - 12 for x in sorted(cached)[1:]), cached   # all but the leader


def test_shared_prefix_wave_recurrent_state_uses_the_coalescing_snapshot(serve, monkeypatch):
    """the same wave when the state cannot rewind / clone at an arbitrary length (recurrent / ring): only the leader's snapshot AT the shared point serves"""
    from kyojin_core.spec import state_iface
    monkeypatch.setattr(state_iface, "rewind_states", lambda *a, **k: False)
    eng, prompts, got = _shared_wave(serve, monkeypatch)
    for i, p in enumerate(prompts):
        c, d = got[i]
        assert c == 200 and d["choices"][0]["text"] == ref_text(p, 12), i
    assert sum(1 for i in got if got[i][1]["usage"]["prompt_tokens_details"]["cached_tokens"] > 0) >= len(prompts) - 1


def test_late_request_clones_an_active_row_counter_kv_at_any_length(serve, monkeypatch):
    """pure row-counter KV: a request arriving after another one has read the shared prefix clones it from that active session at the common
    length (no snapshot needed there), without waiting"""
    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")
    monkeypatch.setenv("KYOJIN_PC_MIN", "16")
    monkeypatch.setattr("kyojin_core.server.engine.batch_min", lambda: 1)
    monkeypatch.setattr(BatchGraphEngine, "_coalesce_hold", lambda self, s: False)
    eng, url = serve(4, delay=0.01)
    base = "shared system prompt: " + "lorem ipsum dolor sit amet " * 6
    pa, pb = base + "[a] answer", base + "[b] answer"
    got = {}
    ta = threading.Thread(target=lambda: got.setdefault("a", call(url + "/v1/completions", {"model": "m", "prompt": pa, "max_tokens": 60, "temperature": 0.0})))
    ta.start()
    t_end = time.time() + 10
    while not any(sl.nxt is not None for sl in list(eng.act.values())) and time.time() < t_end:
        time.sleep(0.002)
    c, raw = call(url + "/v1/completions", {"model": "m", "prompt": pb, "max_tokens": 12, "temperature": 0.0})
    ta.join(30)
    d = json.loads(raw)
    assert c == 200 and d["choices"][0]["text"] == ref_text(pb, 12)
    assert d["usage"]["prompt_tokens_details"]["cached_tokens"] >= len(base), d["usage"]
    assert got["a"][0] == 200 and json.loads(got["a"][1])["choices"][0]["text"] == ref_text(pa, 60)


def _exact_kv_rows(monkeypatch):
    """KV allocated at exactly the rows asked (no page / slack rounding of kv/live.live_cap) and a sampled mixed-step row size"""
    from kyojin_core.kv import live as _live
    for k, v in (("PAGE", 1), ("SLACK", 0.0), ("FLOOR", 1)):
        monkeypatch.setattr(_live, k, v)
    monkeypatch.setattr(BatchGraphEngine, "_row_bytes", 1.0, raising=False)


def test_vram_admits_counts_the_allocated_kv_capacity_and_waits_for_the_row_size(monkeypatch):
    """the KV still to come is the capacity ensure_rows allocates (live_cap: page + 12.5 % slack), not the bare rows; while an admitted request has
    not run its first step (mixed-step activations per row unknown) the next one waits; a sampled row size lifts the hold"""
    import torch
    from types import SimpleNamespace as NS
    from kyojin_core.kv.live import live_cap
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))     # not unified: the 1 GiB margin
    row = 1024
    kv = lambda rows: {"kk": torch.zeros(2, rows, 64), "vv": torch.zeros(2, rows, 64)}
    eng.pool.sess = {1: {"ex": NS(state={"kv0": kv(1024)}), "pos": 0}}
    eng.act = {1: NS(sid=1, dr=None, s=NS(ids=[0] * 1000, max_new=24))}                       # fits its 1024 allocated rows: owes nothing
    free = {"b": 1 << 40}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    new = NS(ids=[0] * 2000, max_new=1000)
    assert not eng._vram_admits(new)                                                    # active one not stepped yet, row size unknown: wait
    eng.pool.sess[1]["pos"] = 512
    assert eng._vram_admits(new)                                                        # stepped (row size sampled or < 64 rows): sized normally
    cap = live_cap(3000)
    assert cap > 3000
    free["b"] = (1 << 30) + 3000 * row + 10                                             # the bare rows fit, the allocated capacity does not
    assert not eng._vram_admits(new)
    free["b"] = (1 << 30) + cap * row + 10
    assert eng._vram_admits(new)


def test_vram_aware_admission_holds_drops_kept_and_kill_flag(monkeypatch):
    """a queued request waits while the KV still to come of the active ones + its own does not fit the free VRAM (minus the margin); kept prefix
    sessions are dropped first; nothing is held with no active request's sizing (CPU) """
    _exact_kv_rows(monkeypatch)                                                            # byte arithmetic below in exact KV rows, activations per row known
    import torch
    from types import SimpleNamespace as NS
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    assert eng._vram_admits(NS(ids=[0] * 10, max_new=10))                            # no CUDA here: never holds
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1 << 40, 1 << 40))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    eng.pool.sess = {1: {"ex": NS(state={}), "pos": 0}}                              # an admitted request that has not read anything: row size unknown
    eng.act = {1: NS(sid=1, dr=None, s=NS(ids=[0] * 10, max_new=10))}
    assert not eng._vram_admits(NS(ids=[0] * 10, max_new=10))                         # the next one waits one tick
    eng.pool.sess[1]["pos"] = 5                                                        # it read a slice but holds no row-growing KV: never held again
    assert eng._vram_admits(NS(ids=[0] * 10, max_new=10))
    eng.stats["admit_vram_hold"] = 0
    row = 1024                                                                         # bytes per KV row: kk + vv [heads 2, rows, dim 64] fp32
    kv = lambda rows: {"kk": torch.zeros(2, rows, 64), "vv": torch.zeros(2, rows, 64)}
    eng.pool.sess = {1: {"ex": NS(state={"kv0": kv(1000), "conv": {"ring": torch.zeros(4)}})}}
    eng.act = {1: NS(sid=1, dr=None, s=NS(ids=[0] * 1000, max_new=3000))}                       # active: 1000 rows allocated, 4000 to come -> 3000 rows owed
    free = {"b": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))     # not unified: the 1 GiB margin
    new = NS(ids=[0] * 2000, max_new=1000)                                             # 3000 rows of its own: 6000 rows * 1 KiB = 6000 KiB needed
    free["b"] = (1 << 30) + 6000 * row + 2 * 16 + 10                                # + 2 x the 16-byte fixed state (ring)
    assert eng._vram_admits(new)
    free["b"] = (1 << 30) + 6000 * row + 2 * 16 - 10                                # the KV fits, not the fixed estimate, nothing kept: admitted
    assert eng._vram_admits(new) and eng.stats.get("admit_vram_hold", 0) == 0
    free["b"] = (1 << 30) + 6000 * row - 10                                            # the KV rows do not fit: held
    assert not eng._vram_admits(new) and eng.stats["admit_vram_hold"] == 1
    dropped = []
    eng.kept = ["k"]

    def drop():
        dropped.append(1)
        eng.kept.clear()
        free["b"] += 100 * row if free["b"] < (1 << 30) + 6000 * row else 0
    eng._evict_victim = lambda spare=(): bool(eng.kept) and (drop() or True)
    assert eng._vram_admits(new) and dropped == [1]                                   # the kept prefix sessions gave the memory back
    free["b"] = (1 << 30) + 6000 * row + 16 + 2                                        # KV + 1x fixed fits, not 2x fixed: kept dropped, admitted
    eng.kept = ["k2"]
    assert eng._vram_admits(new) and dropped == [1, 1]
    free["b"] = (1 << 30) + 6000 * row + 2                                             # KV fits, not KV + 1x fixed state: held
    assert not eng._vram_admits(new) and eng.stats["admit_vram_hold"] == 2
    eng.act, eng.kept, free["b"] = {}, ["k3"], 0                                    # alone: never waits, but drops the kept sessions when it does not fit
    assert eng._vram_admits(new) and dropped == [1, 1, 1]
    free["b"] = 1 << 40
    eng.kept = ["k4"]
    assert eng._vram_admits(new) and eng.kept == ["k4"]                               # it fits: the prefix cache stays


def test_admission_asks_the_vram_guard_for_a_request_alone():
    """a request arriving on an idle engine goes through the VRAM guard too (it may drop kept prefix sessions), and is admitted when it says so"""
    from collections import deque
    from types import SimpleNamespace as NS
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    asked, run = [], []
    eng._vram_admits = lambda s: asked.append(s) or True
    eng._admit_one = lambda s, alone: run.append((s, alone)) or True
    eng._coalesce_hold = lambda s: False
    req = NS(ids=[1, 2, 3], max_new=4, handle=None)
    eng.q, eng.act = deque([req]), {}
    eng._admit()
    assert asked == [req] and run and run[0][0] is req


def test_vram_guard_resets_the_idle_single_session_that_kept_a_long_kv(monkeypatch):
    """the single (speculative) session lives for the engine's life and its KV keeps the rows of the longest request it served: under memory pressure
    an idle one holding any bytes (> 0, even below margin) is reset (KV and graphs freed); a busy one, an empty one or one still kept for prefix reuse is never touched"""
    _exact_kv_rows(monkeypatch)                                                            # byte arithmetic below in exact KV rows, activations per row known
    import torch
    from types import SimpleNamespace as NS
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=200000, slots=4, log=lambda *a: None)
    row = 16384                                                                            # bytes per KV row: the 100K-row session (1.6 GB) is above the 1 GiB margin
    kv = lambda rows: {"kk": torch.zeros(2, rows, 1024), "vv": torch.zeros(2, rows, 1024)}
    free = {"b": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))     # not unified: the 1 GiB margin
    resets = []

    def reset():
        resets.append(1)
        eng.pool.sess[eng.sid] = {"ex": NS(state={"kv0": kv(16)})}
        free["b"] += 100000 * row
    eng._reset_session = reset
    solo = eng.sid
    eng.pool.sess = {solo: {"ex": NS(state={"kv0": kv(100000)})}, 7: {"ex": NS(state={"kv0": kv(100)})}}   # the solo session served 100K rows
    eng.act = {7: NS(sid=7, dr=None, s=NS(ids=[0] * 100, max_new=100))}
    eng.kept, eng.cur = [], None
    new = NS(ids=[0] * 1000, max_new=100)
    free["b"] = (1 << 30) + 500 * row                                                  # 1100 + 100 rows owed do not fit
    assert eng._vram_admits(new) and resets == [1]
    eng.pool.sess[solo] = {"ex": NS(state={"kv0": kv(100000)})}
    free["b"] = (1 << 30) + 500 * row
    for busy in ("act", "cur", "kept"):                                                 # never while it serves or is kept for reuse
        eng.act = {7: NS(sid=7, dr=None, s=NS(ids=[0] * 100, max_new=100))} | ({solo: NS(sid=solo, dr=None, s=NS(ids=[0] * 10, max_new=1))} if busy == "act" else {})
        eng.cur = NS() if busy == "cur" else None
        eng.kept = [[solo, [0] * 10]] if busy == "kept" else []
        eng._drop_kept = lambda: None                                                   # (keeps the kept entry in place for this check)
        assert not eng._vram_admits(new) and resets == [1], busy
    eng.act, eng.cur, eng.kept = {7: NS(sid=7, dr=None, s=NS(ids=[0] * 100, max_new=100))}, None, []
    eng.pool.sess[solo] = {"ex": NS(state={"kv0": kv(512)})}                            # small: 512 rows = 8 MiB < 1 GiB margin, still > 0 -> reset under pressure
    assert eng._vram_admits(new) and resets == [1, 1]
    free["b"] = (1 << 30) + 500 * row
    eng.pool.sess[solo] = {"ex": NS(state={})}                                          # empty idle solo (0 bytes held): no reset
    assert not eng._vram_admits(new) and resets == [1, 1]


def test_vram_end_ignores_permanent_growth_and_small_slices(monkeypatch):
    """_vram_end tracks only transient activation peak per row on >=64-row steady steps: KV page doublings, prefix snapshots, and 16-row tail slices
    must never poison _row_bytes into clamping subsequent mixed prefills to MIN_SLICE."""
    import torch
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=131072, slots=4, log=lambda *a: None)
    cur = {"alloc": 17 << 30, "peak": 17 << 30, "free": 4 << 30}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: cur["alloc"])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: cur["peak"])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: cur["alloc"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (cur["free"], 24 << 30))
    a0 = cur["alloc"]
    # 1) Tiny 16-row tail slice with 256 MiB fixed workspace: skipped (must not poison _row_bytes to 16 MiB/row)
    cur["peak"] = a0 + (256 << 20)
    eng._vram_end(a0, 16)
    assert getattr(eng, "_row_bytes", 0.0) == 0.0
    # 2) 256-row step where KV doubled / psnap allocated (+128 MiB permanent, +384 MiB copy peak): skipped
    cur["alloc"], cur["peak"] = a0 + (128 << 20), a0 + (384 << 20)
    eng._vram_end(a0, 256)
    assert getattr(eng, "_row_bytes", 0.0) == 0.0
    # 3) Steady-state 256-row step with +2 MiB permanent and +256 MiB transient peak: records 1 MiB/row accurately
    a0 = cur["alloc"]
    cur["alloc"], cur["peak"] = a0 + (2 << 20), a0 + (258 << 20)
    eng._vram_end(a0, 256)
    assert abs(eng._row_bytes - (1 << 20)) < 1e-3
    # With 4 GiB free and 768 MiB margin -> ~3328 rows fit: 256 rows is uncapped, 4096 rows is capped cleanly
    assert eng._vram_rows(256, n_dec=1) == 256
    assert 3000 <= eng._vram_rows(4096, n_dec=0) < 4096
    # Tight: 256 MiB on the device + 2 GiB cached the allocator could not reuse -> only the device memory counts (cache-counted: 1536 rows)
    cur["free"], cur["alloc"] = 256 << 20, cur["alloc"]
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: cur["alloc"] + (2 << 30))
    assert eng._vram_rows(4096, n_dec=0) == 16
    assert eng._vram_rows(256, n_dec=0) == 16                                           # even a small step: the cache never counts
    freed = []

    def empty():                                                                        # the cache goes back to the device: now it is free
        freed.append(1)
        cur["free"] = (256 << 20) + (2 << 30)
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: cur["alloc"])
    monkeypatch.setattr(eng, "_empty_cache", empty)
    eng._reclaimed_cached = -1
    assert eng._vram_rows(256, n_dec=0) == 256 and eng._vram_rows(256, n_dec=0) == 256 and freed == [1]


def test_vram_end_reads_the_step_before_its_prefix_snapshots(monkeypatch):
    """the prefix marks taken after a prompt pass copy state (33 MiB a session on a short-conv hybrid): counted as growth of the pass, no pass was ever sampled and
    the first burst of a server was admitted one prompt per pass. The pass is read when its forward ends; the copies it made at marks inside it are expected growth"""
    import torch
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=131072, slots=4, log=lambda *a: None)
    eng._kv_per = 60 << 10
    a0, M = 20 << 30, 1 << 20
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: a0 + 300 * M)         # after the marks
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: a0 + 600 * M)
    eng._vram_end(a0, 256)
    assert eng._row_bytes == 0.0
    eng._vram_end(a0, 256, (a0 + 8 * M, a0 + 520 * M))
    assert eng._row_bytes == 2 * M
    eng._row_bytes, eng._step_peaks = 0.0, {}
    eng._vram_end(a0, 256, (a0 + 150 * M, a0 + 520 * M))
    assert eng._row_bytes == 0.0
    eng._vram_end(a0, 256, (a0 + 150 * M, a0 + 520 * M), 132 * M)
    assert eng._row_bytes == 370 * M / 256


def test_vram_end_samples_a_step_that_grew_only_its_own_rows_kv(monkeypatch):
    """a 512-row step writes its rows' KV (34 MiB at 68 KiB per row, trunk + drafter): above the fixed 16 MiB but expected, so it is sampled and the
    guard arms (before: every such Inkling2 step was skipped, _row_bytes stayed 0, 10 users at the fit context went OOM); a KV table doubling
    (+400 MiB) is still skipped"""
    import torch
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=131072, slots=4, log=lambda *a: None)
    eng._kv_per, eng._dr_kv_per = 60 << 10, 8 << 10
    cur = {"alloc": 20 << 30, "peak": 20 << 30, "free": 2 << 30}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: cur["alloc"])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: cur["peak"])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: cur["alloc"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (cur["free"], 24 << 30))
    a0 = cur["alloc"]
    cur["alloc"], cur["peak"] = a0 + (400 << 20), a0 + (1200 << 20)
    eng._vram_end(a0, 512)
    assert getattr(eng, "_row_bytes", 0.0) == 0.0
    a0 = cur["alloc"]
    cur["alloc"], cur["peak"] = a0 + (34 << 20), a0 + (34 << 20) + (1280 << 20)
    eng._vram_end(a0, 512)
    assert abs(eng._row_bytes - (1280 << 20) / 512) < 1e-3
    # 2 GiB free, 768 MiB margin, 2.5 MiB per row -> 512 rows: capped to ~512 - n_dec, never above
    assert eng._vram_rows(512, n_dec=2) < 512


def test_window_layers_on_live_rows_are_admitted_by_the_rows_they_reach(monkeypatch):
    """a window layer holds the rows of its session up to its ring, never a ring per session: a short request owes a page, a long one the ring"""
    _exact_kv_rows(monkeypatch)
    import torch
    from types import SimpleNamespace as NS
    from kyojin_core.kv import window_rows as WR
    from kyojin_core.server.batch_vram import session_kv_rows, window_kv
    st = {"_win_rows": True, "_ring_win": 2048, "n": 100, "kk": torch.zeros(2, 256, 64), "vv": torch.zeros(2, 256, 64)}      # 1 KiB per row
    full = {"_win_rows": True, "kk": torch.zeros(2, 256, 64), "vv": torch.zeros(2, 256, 64), "n": 100}      # the pool marks every layer
    sess = {"ex": NS(state={"w": st, "f": full})}
    assert window_kv(sess) == (1024.0, 256, 2048) and session_kv_rows(sess) == (1024.0, 256, 0)
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    eng.pool.sess = {1: sess}
    eng.act = {1: NS(sid=1, dr=None, s=NS(ids=[0] * 100, max_new=100))}                    # want 200 rows, 256 held: owes nothing
    free = {"b": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))
    for ids, new, rows in ((100, 100, 200 + 232), (2000, 20, 2020 + 3072 + 2000), (9000, 1000, 10000 + 3072 + 2048)):      # + the window rows its mark copies
        free["b"] = (1 << 30) + (rows - 8) * 1024
        assert not eng._vram_admits(NS(ids=[0] * ids, max_new=new))
        free["b"] = (1 << 30) + (rows + 8) * 1024
        assert eng._vram_admits(NS(ids=[0] * ids, max_new=new))
    assert eng.stats.get("admit_vram_error", 0) == 0
    WR.grow(st, 2000, 100)
    assert not st.get("_ring") and 2000 <= st["kk"].shape[1] < 3072
    WR.grow(st, 2900, 2000)
    assert st["_ring"] == st["kk"].shape[1] == 3072 and WR.held(st)[1:] == (3072, 2048)
    fresh = {"w": {"_win_rows": True}, "f": {"max_ctx": 9}, "used": {"_win_rows": 5, "kk": 0}}
    WR.plan(fresh, 700)
    assert fresh == {"w": {"_win_rows": 700}, "f": {"max_ctx": 9}, "used": {"_win_rows": 5, "kk": 0}}


def test_vram_admits_counts_the_fixed_context_of_a_drafter(monkeypatch):
    """a drafter on fixed rings (context_bytes) is owed by the queued request, is paid by the lane that holds one, and is not owed by a lane without"""
    _exact_kv_rows(monkeypatch)
    import torch
    from types import SimpleNamespace as NS
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    eng.pool.spec_head = (lambda: None, "block")
    ring = 300 << 20
    kv = lambda: {"kk": torch.zeros(2, 4000, 64), "vv": torch.zeros(2, 4000, 64)}          # 1 KiB per row, every row of the lanes allocated
    dr = NS(context_bytes=lambda: ring)
    eng.pool.sess = {1: {"ex": NS(state={"kv0": kv()}), "dr": dr}, 2: {"ex": NS(state={"kv0": kv()})}}
    eng.act = {1: NS(sid=1, dr=dr, s=NS(ids=[0] * 1000, max_new=3000)), 2: NS(sid=2, dr=None, s=NS(ids=[0] * 1000, max_new=3000))}
    free = {"b": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))
    new = NS(ids=[0] * 2000, max_new=1000)
    free["b"] = (1 << 30) + 3000 * 1024 + ring - 100
    assert not eng._vram_admits(new) and eng.stats["admit_vram_hold"] == 1
    free["b"] = (1 << 30) + 3000 * 1024 + ring + 100
    assert eng._vram_admits(new) and eng.stats.get("admit_vram_error", 0) == 0


def test_vram_admits_counts_drafter_kv_and_flushes_cache(monkeypatch):
    """_vram_admits includes attached drafter KV (kv_bytes_per_token / kv_rows) alongside trunk KV and flushes torch.cuda.empty_cache on eviction."""
    _exact_kv_rows(monkeypatch)                                                            # byte arithmetic below in exact KV rows, activations per row known
    import torch
    from types import SimpleNamespace as NS
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    eng.pool.spec_head = (lambda: None, "mtp")
    row = 1024
    kv = lambda rows: {"kk": torch.zeros(2, rows, 64), "vv": torch.zeros(2, rows, 64)}
    dr = NS(kv_bytes_per_token=lambda: 512, kv_rows=lambda: 500)                       # 512 B/row drafter KV, 500 rows allocated -> 3500 rows owed
    eng.pool.sess = {1: {"ex": NS(state={"kv0": kv(1000)}), "dr": dr}}
    eng.act = {1: NS(sid=1, dr=dr, s=NS(ids=[0] * 1000, max_new=3000))}
    free, flushes = {"b": 0}, []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: flushes.append(1))
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))     # not unified: the 1 GiB margin
    new = NS(ids=[0] * 2000, max_new=1000)                                             # trunk: (3000+3000)*1024 = 6000 KiB; dr: (3500+3000)*512 = 3250 KiB
    free["b"] = (1 << 30) + 6000 * row + 100                                           # enough for trunk KV alone, NOT trunk + drafter KV -> held!
    assert not eng._vram_admits(new) and eng.stats["admit_vram_hold"] == 1
    free["b"] = (1 << 30) + 6000 * row + 6500 * 512 + 100                              # enough for trunk + drafter KV -> admitted
    assert eng._vram_admits(new)
    free["b"] = (1 << 30) + 6000 * row                                                 # trigger kept drop -> empty_cache flushed
    eng.kept = ["k"]
    eng._evict_victim = lambda spare=(): bool(eng.kept) and (eng.kept.clear(), free.__setitem__("b", (1 << 30) + 6000 * row + 6500 * 512 + 100)) is not None
    assert eng._vram_admits(new) and flushes == [1]


def test_vram_admits_guards_mla_fixed_buffers_and_unified_host_mem(monkeypatch):
    """MLA / SWA-pool / kpool models preallocate fixed KV buffers (per == 0, fixed > 0): _vram_admits must still guard admission, reset idle solo
    sessions (releasing fixed KV + captured graphs), and cap free memory by host MemAvailable on unified-memory APUs so GTT never pushes into swap."""
    _exact_kv_rows(monkeypatch)                                                            # byte arithmetic below in exact KV rows, activations per row known
    import torch
    from types import SimpleNamespace as NS
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=32768, slots=4, log=lambda *a: None)
    gb = 1 << 30
    # MLA session: no kk/vv (per == 0), 4 MiB fixed tensor scaled to represent 4 GiB via monkeypatched _kv_rows
    eng.sid = 0
    eng.pool.sess = {0: {"ex": NS(state={})}, 1: {"ex": NS(state={})}}
    eng.act = {1: NS(sid=1, dr=None, s=NS(ids=[0] * 32, max_new=256))}
    kv_map = {0: (0.0, 0, 5 * gb), 1: (0.0, 0, 5 * gb)}
    eng._kv_rows = lambda sid: kv_map.get(sid, (0.0, 0, 0))
    dev_free, host_avail, resets = {"b": 40 * gb}, {"b": 7 * gb}, []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (dev_free["b"], 112 * gb))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: (host_avail["b"], 124 * gb)))
    monkeypatch.setattr(eng, "_unified", lambda: True)

    def reset_solo():
        resets.append(1)
        kv_map[0] = (0.0, 0, 0)
        host_avail["b"] += 6 * gb                                      # freeing solo MLA KV + HIP graphs returns 6 GiB of unified RAM

    eng._reset_session = reset_solo
    new = NS(ids=[0] * 32, max_new=256)
    # Unified APU (112 GiB >= 0.7 * 124 GiB): default 4 GiB margin, host_avail=7 GiB < 5+4 GiB even though dev_free=40 GiB -> resets idle solo -> admits!
    assert eng._vram_admits(new) and resets == [1] and eng.stats["admit_vram_reset_solo"] == 1
    # Now host_avail=7 GiB again and solo already empty -> 5 GiB fixed > 7 - 4 GiB -> held cleanly instead of thrashing into swap!
    host_avail["b"] = 7 * gb
    assert not eng._vram_admits(new) and eng.stats["admit_vram_hold"] == 1
    # Unallocated active slot 2 also reserves its 5 GiB owed_fix so two slots cannot burst past free RAM together
    eng.act[2] = NS(sid=2, dr=None, s=NS(ids=[0] * 32, max_new=256))
    host_avail["b"] = 12 * gb                                          # 12 - 4 = 8 GiB < 5 (new) + 5 (owed_fix for slot 2) -> held!
    assert not eng._vram_admits(new) and eng.stats["admit_vram_hold"] == 2
    host_avail["b"] = 15 * gb                                          # 15 - 4 = 11 GiB >= 10 GiB -> admitted!
    assert eng._vram_admits(new)


def _alternate(url, n_turns=3):
    """two clients taking turns (A0 A1 A0 A1 ...), each turn = its previous prompt + the reply + new text: cached tokens per turn"""
    prompts = [f"agent {k} system prompt " * 13 for k in range(2)]
    got = [[], []]
    for t in range(n_turns):
        for k in range(2):
            c, raw = call(url + "/v1/completions", {"model": "m", "prompt": prompts[k], "max_tokens": 12, "temperature": 0.0})
            assert c == 200
            d = json.loads(raw)
            got[k].append(d["usage"]["prompt_tokens_details"]["cached_tokens"])
            prompts[k] += d["choices"][0]["text"] + f" turn {t} more" * 2
    return got


@pytest.mark.parametrize("ring", [False, True])
def test_two_clients_taking_turns_keep_their_prefixes(serve, monkeypatch, ring):
    """a lone request that misses parks the conversation the single session holds (clone into a free session, kept) before overwriting
    it: two agents taking turns each reuse their own prefix (they lost it every turn: 2-agent reuse measured 0.000 on Strix)"""
    if ring:                                                           # recurrent / ring state: only the prompt-end snapshot serves
        from kyojin_core.spec import state_iface
        monkeypatch.setattr(state_iface, "rewind_states", lambda *a, **k: False)
    eng, url = serve(4)
    got = _alternate(url)
    assert [g[0] for g in got] == [0, 0] and all(c >= 280 for g in got for c in g[1:]), got
    assert eng.stats["pc_park"] >= 1 and len(eng.kept) == 2


@pytest.mark.parametrize("ring", [False, True])
def test_a_single_session_given_back_for_room_keeps_its_prefix(serve, monkeypatch, ring):
    """a full card closes the idle single session (ensure_device_room): its conversation goes to host RAM first, and its next turn reads only
    what is new"""
    if ring:
        from kyojin_core.spec import state_iface
        monkeypatch.setattr(state_iface, "rewind_states", lambda *a, **k: False)
    eng, url = serve(4)
    monkeypatch.setattr(eng, "PARK_LEAST", 0)                          # this prompt is short
    monkeypatch.setattr(eng, "_reclaim_dead", lambda: None)            # device memory calls: the toy sessions hold none, CPU runs too
    monkeypatch.setattr(eng, "_copy_gain", lambda got: got)
    prompt = "agent one system prompt " * 13

    def turn(text):
        c, raw = call(url + "/v1/completions", {"model": "m", "prompt": text, "max_tokens": 12, "temperature": 0.0})
        assert c == 200
        return json.loads(raw)

    first = turn(prompt)
    deadline = time.monotonic() + 5
    while eng.cur is not None or eng.act:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    old = eng.sid
    held = eng.pool.sess[old]
    assert held["pos"] > 0 and eng._give_back_solo()
    assert eng.pool.sess.get(eng.sid) is not held and not eng.pool.sess[eng.sid].get("pos") and not eng.kept
    second = turn(prompt + first["choices"][0]["text"] + " and then")
    assert second["usage"]["prompt_tokens_details"]["cached_tokens"] >= 0.9 * first["usage"]["prompt_tokens"]


def test_parking_needs_two_kept_sessions(serve, monkeypatch):
    monkeypatch.setenv("KYOJIN_PC_KEEP", "1")                              # one kept session: nothing to park into
    eng2, url2 = serve(4)
    assert _alternate(url2, 2) == [[0, 0], [0, 0]] and "pc_park" not in eng2.stats and len(eng2.kept) == 1


@pytest.mark.parametrize("ring", [False, True])
def test_park_held_guards_eviction_and_kept_length(serve, monkeypatch, ring):
    """_park_held on an idle engine: a prompt that continues the held conversation parks nothing; an unrelated one copies it into a new
    session that is kept (the OLDER other kept session is the one evicted), with every row the single session holds"""
    if ring:
        from kyojin_core.spec import state_iface
        monkeypatch.setattr(state_iface, "rewind_states", lambda *a, **k: False)
    eng, url = serve(4)
    _alternate(url, 1)                                                 # A0 then B0: the single session holds B0, A0 was parked
    ents = {e[0]: list(e[1]) for e in eng.kept}
    assert eng.sid in ents and len(ents) == 2
    held = ents[eng.sid]
    other = next(s for s in ents if s != eng.sid)
    assert eng._park_held(held + [5] * 10) is None and len(eng.kept) == 2
    got, cp = [], eng.pool.clone_prefix
    monkeypatch.setattr(eng.pool, "clone_prefix", lambda *a, **k: (got.append(cp(*a, **k)), got[-1])[1])
    dst = eng._park_held([7] * 300)
    kept = {e[0]: list(e[1]) for e in eng.kept}
    assert dst is not None and set(kept) == {eng.sid, dst} and other not in eng.pool.sess
    assert got == [len(held)] and kept[dst] == held


def test_park_held_skips_a_short_conversation_without_cloning(serve, monkeypatch):
    eng, url = serve(4)
    _alternate(url, 1)
    monkeypatch.setenv("KYOJIN_PC_MIN", "400")                         # the held conversation (~300 tokens) is below the reuse floor
    calls = []
    cp = eng.pool.clone_prefix
    monkeypatch.setattr(eng.pool, "clone_prefix", lambda *a, **k: (calls.append(1), cp(*a, **k))[1])
    n = len(eng.pool.sess)
    assert eng._park_held([7] * 300) is None and calls == [] and len(eng.pool.sess) == n


def test_a_clone_moves_into_the_buffers_the_session_had():
    from kyojin_core.spec.state_iface import buffers_of, into_buffers
    st = {"kk": torch.zeros(2, 512, 4), "vv": torch.zeros(2, 512, 4), "n": 0}
    had = buffers_of({"a": st})
    st.update(kk=torch.ones(2, 256, 4), vv=torch.ones(2, 1024, 4), n=100)          # what a clone leaves: private buffers
    into_buffers({"a": st}, had)
    assert st["kk"] is had["a", "kk"] and bool((st["kk"][:, :256] == 1).all())    # fewer rows: the session's own buffer holds them
    assert st["vv"] is not had["a", "vv"] and st["vv"].shape[1] == 1024            # more than it holds: the clone's stays


def _with_graphs(serve, graphs: bool):
    """4 slots; graphs: the single session's decoder holds a captured one"""
    eng, url = serve(4)
    assert call(url + "/v1/completions", {"model": "m", "prompt": "hi", "max_tokens": 1})[0] == 200
    eng.pool.sess[eng.sid]["gspec"] = SimpleNamespace(drafts=False, dr=None, vram_off=False, disk_drafter=lambda: None,
                                                      _g={1: SimpleNamespace(live=lambda: True)} if graphs else {})
    return eng, url


@pytest.mark.parametrize("ring", [False, True])
def test_a_lone_hit_on_a_copy_goes_on_in_the_single_session_that_holds_graphs(serve, monkeypatch, ring):
    """a copy has no captured graphs: its lone turn moves into the single session, whose decoder has them, and what that one held is kept
    in its place. Each client reuses what it reused from the copies, and gets the same text."""
    if ring:
        from kyojin_core.spec import state_iface
        monkeypatch.setattr(state_iface, "rewind_states", lambda *a, **k: False)
    plain_eng, plain_url = _with_graphs(serve, False)
    plain = _alternate(plain_url, 3)
    assert "pc_hit_to_single" not in plain_eng.stats                   # no graphs anywhere: a hit is read where it is
    eng, url = _with_graphs(serve, True)
    single = eng.sid
    moved, on = eng._onto_single, []
    monkeypatch.setattr(eng, "_onto_single", lambda ids, hit: (on.append((hit[0], moved(ids, hit))), on[-1][1])[1])
    assert _alternate(url, 3) == plain and plain[0][2] > plain[0][1] > 0
    assert eng.stats["pc_hit_to_single"] >= 3 and eng.sid == single
    assert all(to == (single, to[1]) for _, to in on) and len({e[0] for e in eng.kept}) == len(eng.kept)
    assert set(eng.pool.sess) == {e[0] for e in eng.kept} | {single}  # every copy moved out of is closed


def test_a_lone_hit_stays_on_its_copy_when_the_card_has_no_room_to_move_it(serve, monkeypatch):
    plain = _alternate(_with_graphs(serve, False)[1], 3)
    eng, url = _with_graphs(serve, True)
    room, asked, hits = eng._copy_room, [], []
    monkeypatch.setattr(eng, "_copy_room", lambda sid, rows, spare=None: room(sid, rows) if spare is None else asked.append((sid, spare)))
    move = eng._onto_single
    monkeypatch.setattr(eng, "_onto_single", lambda ids, hit: (hits.append((hit, move(ids, hit))), hits[-1][1])[1])
    assert _alternate(url, 3) == plain
    assert asked and all(spare == eng.sid != sid for sid, spare in asked)
    assert all(to == hit for hit, to in hits) and "pc_hit_to_single" not in eng.stats


@pytest.mark.parametrize("held, copied", [(0, True), (4000, False), (2000, True)])
def test_an_evicted_session_is_copied_only_for_what_the_host_lacks(serve, held, copied):
    """the host gives back `held` rows of a 4500-row conversation: the 500 left are read again, 2500 are worth a copy"""
    eng, _ = serve(4)
    saved = []
    eng.park = SimpleNamespace(peek=lambda ids: held, save=lambda *a: saved.append(1) or True, covers=lambda ids: True, trim=lambda: False, clear=lambda: None)
    sid = eng.pool.open()
    assert eng._park_evicted([sid, list(range(4500))]) and bool(saved) == copied


class _SpillBe(BackendHooks):
    can_spill_experts = True

    def __init__(self, cap=1 << 40):
        self.cap, self.calls = cap, []

    def spill_experts(self, n):
        got = min(n, self.cap)
        self.cap -= got
        self.calls.append(got)
        return got


def _oom_stream(eng, fails):
    orig = eng.pool.prefill

    def flaky(*a, **k):                                                # the lane's prefill runs out of device memory `fails` times, then fits
        if fails:
            fails.pop()
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 128.00 MiB")
        return orig(*a, **k)
    eng.pool.prefill = flaky


def test_solo_oom_before_first_token_moves_experts_and_restarts(serve):
    eng, url = serve(1)
    eng.pool.be = _SpillBe()
    _oom_stream(eng, [1])
    c, raw = call(url + "/v1/chat/completions", body("hello", 20))
    assert (c, text(raw)) == (200, ref_text("hello\nA:", 20))         # same text as a request that never ran short
    assert eng.pool.be.calls == [1 << 30] and eng.stats.get("oom_spill") == 1 and not eng.stats.get("oom")


@pytest.mark.parametrize("slots", [1, 4])
def test_solo_oom_without_spill_backend_restarts_once(serve, slots):
    eng, url = serve(slots)
    _oom_stream(eng, [1])
    c, raw = call(url + "/v1/chat/completions", body("hello", 20))
    assert (c, text(raw)) == (200, ref_text("hello\nA:", 20))
    assert eng.stats.get("oom_restart") == 1 and not eng.stats.get("oom") and not eng.stats.get("oom_spill")


def test_solo_oom_twice_without_spill_backend_fails(serve):
    eng, url = serve(1)
    _oom_stream(eng, [1, 1])
    call(url + "/v1/chat/completions", body("hello", 20))
    assert eng.stats.get("oom") == 1 and eng.stats.get("oom_restart") == 1 and not eng.stats.get("oom_spill")


def test_solo_oom_retries_are_bounded(serve):
    eng, url = serve(1)
    eng.pool.be = _SpillBe()
    _oom_stream(eng, [1] * 10)
    call(url + "/v1/chat/completions", body("hello", 20))
    assert len(eng.pool.be.calls) == 3 and eng.stats.get("oom") == 1


def test_pc_keep_default_follows_the_slots(monkeypatch):
    monkeypatch.delenv("KYOJIN_PC_KEEP", raising=False)
    from kyojin_core.engine import sched as be
    BatchGraphEngine(BPool(8, 0.0), ctx=1000, slots=8, log=lambda *a: None)
    assert be.pc_keep() == 8
    BatchGraphEngine(BPool(1, 0.0), ctx=1000, slots=1, log=lambda *a: None)
    assert be.pc_keep() == 2
    monkeypatch.setenv("KYOJIN_PC_KEEP", "3")
    assert be.pc_keep() == 3


def test_vram_admission_reuses_the_kept_conversation_it_continues(monkeypatch):
    """a request continuing a kept session needs only the KV rows it does not hold yet: no kept session is dropped for it; the others go one at a time, oldest first"""
    _exact_kv_rows(monkeypatch)
    monkeypatch.setenv("KYOJIN_PC_MIN", "64")
    import torch
    from types import SimpleNamespace as NS
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    free = {"b": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (free["b"], 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))
    kv = lambda rows: {"kk": torch.zeros(2, rows, 64), "vv": torch.zeros(2, rows, 64)}
    row = 1024
    eng.pool.sess = {1: {"ex": NS(state={"kv0": kv(10), "conv": {"ring": torch.zeros(4)}})}, 2: {"ex": NS(state={"kv0": kv(10), "conv": {"ring": torch.zeros(4)}})},
                     3: {"ex": NS(state={"kv0": kv(10), "conv": {"ring": torch.zeros(4)}})}}
    eng.act = {}
    eng.kept = [[2, list(range(100))], [3, list(range(500, 600))]]
    evicted = []
    monkeypatch.setattr(eng, "_evict", lambda ent, park=True: evicted.append(ent[0]))
    new = NS(ids=list(range(100)) + [7] * 50, max_new=10)                              # continues session 2 (100 shared tokens), 160 rows of its own
    free["b"] = (1 << 30) + 160 * row + 1                                              # its KV fits, KV + 2x fixed state does not
    assert eng._vram_admits(new)
    assert evicted == [] and eng.stats.get("admit_vram_reuse_kept") == 1 and len(eng.kept) == 2
    free["b"] = (1 << 30) + (160 - 10) * row - 1                                       # not even the rows beyond its 10 held fit: others go one at a time, never session 2
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: free.__setitem__("b", free["b"] + 400 * row), raising=False)
    eng._vram_admits(new)
    assert evicted == [3] and [e[0] for e in eng.kept] == [2]


def test_fixed_state_of_a_lane_is_not_latched_at_the_solo_sessions_verify_history(monkeypatch):
    """the engine's own solo session is armed for R verify rows (q27: rec [1, 8, ...] = 576 MiB) while a batch lane keeps one row (72 MiB): with no arena
    (not created yet / refused) both count ONE row, and the fixed bytes of a lane are never latched at the first, larger reading (every lane was costed 8x:
    9 lanes admitted on a card that holds ~50)"""
    import torch
    from types import SimpleNamespace as NS
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=100000, slots=4, log=lambda *a: None)
    gdn = lambda r: {"conv": torch.zeros(1, 4, 8), "rec": torch.zeros(1, r, 2, 4, 4), "_K": 4}
    eng.pool.sess = {1: {"ex": NS(state={"g": gdn(8)}), "pos": 0}, 2: {"ex": NS(state={"g": gdn(1)}), "pos": 0}}
    f1, f2 = eng._kv_rows(1)[2], eng._kv_rows(2)[2]
    assert f1 == f2 == (4 * 8 + 2 * 4 * 4) * 4                                           # one history row each
    monkeypatch.setattr(BatchGraphEngine, "_unified", lambda self: False)
    monkeypatch.setattr(BatchGraphEngine, "_host_mem_info", staticmethod(lambda: None))
    monkeypatch.setattr(BatchGraphEngine, "_row_bytes", 1.0, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1 << 40, 24 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a: 0)
    eng._kv_fixed = 576 << 20                                                           # a stale reading from before the arena was refused
    eng._vram_admits(NS(ids=[0] * 4, max_new=4))
    assert eng._kv_fixed == f1


def test_lone_prefix_hit_on_the_lane_path(serve, monkeypatch):
    """a lone follow-up on the lane path (KYOJIN_SOLO_LANE=1) reuses the previous prompt (solo hit rules) and decodes the same text"""
    monkeypatch.setenv("KYOJIN_PC_KEEP", "2")
    monkeypatch.setenv("KYOJIN_PC_MIN", "4")
    eng, url = serve(4)
    p1 = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
    assert call(url + "/v1/completions", {"model": "m", "prompt": p1, "max_tokens": 12, "temperature": 0.0})[0] == 200
    p2 = p1 + " nu xi omicron"
    h2 = eng.submit([ord(ch) for ch in p2], max_new=12)
    ev2 = []
    while True:
        e = h2.events.get(timeout=10)
        ev2.append(e)
        if e[0] == "done":
            break
    assert ev2[-1][2]["cached_tokens"] >= len(p1) - 1 and eng.stats["pc_hit"] >= 1
    assert "".join(chr(e[1]) for e in ev2 if e[0] == "tok") == ref_text(p2, 12)


def test_a_round_takes_back_the_memory_of_kept_sessions(monkeypatch):
    """finished requests stay as prefix cache; with nothing left to admit, nothing evicted them and the last running requests ran out of memory.
    A round under the admission margin evicts the oldest kept sessions, only as many as it needs, and none while no request runs"""
    from kyojin_core.engine import tick as T
    from kyojin_core.server import batch_vram as V
    import kyojin_core.server.batch_engine as BE
    eng = BatchGraphEngine(BPool(4, 0.0), ctx=4096, slots=4, log=lambda *a: None)
    free, ticks = {"b": 300 << 20, "cache": 0}, []

    def flush():
        free["b"], free["cache"] = free["b"] + free["cache"] // 2, free["cache"] - free["cache"] // 2      # half of it is pieces of blocks in use
    monkeypatch.setattr(BE, "_rt", lambda: SimpleNamespace(accel=lambda: True, mem_info=lambda: (free["b"], 24 << 30), empty_cache=flush))
    monkeypatch.setattr(BE, "mix_budget", lambda be: 512)
    monkeypatch.setattr(BE, "prefill_budget", lambda be: 2048)
    monkeypatch.setattr(eng, "_unified", lambda: False)
    eng._host_mem_info = lambda: (100 << 30, 124 << 30)
    monkeypatch.setattr(V, "dev_free_bytes", lambda unified, host=None: free["b"])
    monkeypatch.setattr(V, "cached_bytes", lambda: free["cache"])
    eng.prefix.victim = lambda spare=(): eng.kept[0] if eng.kept else None
    monkeypatch.setattr(T.Tick, "_tick", lambda self: ticks.append(free["b"] >> 20))

    def evict(spare=()):
        if not eng.kept:
            return False
        eng.kept.pop(0)
        free["b"] += 400 << 20
        return True
    eng._evict_victim = evict
    eng.kept = [[i, [0]] for i in (11, 12, 13)]
    eng.act = {}
    eng._tick()
    assert len(eng.kept) == 3
    eng.act = {7: SimpleNamespace(nxt=5)}
    eng._tick()
    assert [k[0] for k in eng.kept] == [13] and ticks[-1] == 1100 and eng.stats["round_vram_drop_kept"] == 2
    eng._tick()
    assert len(eng.kept) == 1
    eng._row_bytes = float(1 << 20)                                                   # 512 rows still fit in the 1 GiB margin
    eng._tick()
    assert len(eng.kept) == 1
    eng.act = {7: SimpleNamespace(nxt=None)}                                          # nobody decodes: this tick may read 2048 prompt rows at once
    eng._tick()
    assert not eng.kept
    free["b"], free["cache"], eng.kept, eng.act = 700 << 20, 600 << 20, [[14, [0]], [15, [0]]], {7: SimpleNamespace(nxt=5)}
    eng._tick()                                                                       # 1300 MiB with the allocator's cache, 1000 once it is given back
    assert [k[0] for k in eng.kept] == [15] and ticks[-1] >= 1024
    eng.act = {}


def test_warm_wave_runs_every_bucket_and_leaves_nothing(monkeypatch):
    # the toy pool allocates nothing on a card: on an accelerator its steps measure 0 bytes per row and admission would stay at one unread request a tick
    monkeypatch.setattr(BatchGraphEngine, "_vram_admits", lambda self, s: True)
    pool = BPool(8)
    eng = BatchGraphEngine(pool, slots=8, log=lambda *a: None, warm_ids=list(range(20, 60)))
    stats, sess = dict(eng.stats), set(pool.sess)
    eng._plain_rt[8] = [9, 1.0]
    eng._warm_wave()
    assert {8, 4, 2} <= set(pool.batches) and pool.mixed
    assert dict(eng.stats) == stats and not eng.rates and not eng._recent and not eng._plain_rt
    assert not eng.kept and not eng.act and not eng.q and set(pool.sess) == sess
    ids = list(range(30, 50))
    fresh = BatchGraphEngine(BPool(8), slots=8, log=lambda *a: None)

    def toks(e):
        h = e.submit(ids, max_new=6)
        while e.q or e._busy():
            e._guarded_step()
        return [ev[1] for ev in h.events.queue if ev[0] == "tok"]
    assert len(toks(eng)) == 6 and toks(eng) == toks(fresh)


def test_warm_wave_failure_and_one_slot_are_quiet(monkeypatch):
    said = []
    eng = BatchGraphEngine(BPool(4), slots=4, log=said.append, warm_ids=[5, 6, 7])
    monkeypatch.setattr(eng, "submit", lambda *a, **k: (_ for _ in ()).throw(ValueError("no")))
    eng._warm_wave()
    assert any("warm wave skipped" in x for x in said)
    one = BPool(1)
    BatchGraphEngine(one, slots=1, log=said.append, warm_ids=[5, 6, 7])._warm_wave()
    assert not one.batches and not one.mixed


def test_every_user_of_a_full_wave_finds_its_first_turn_again(serve, monkeypatch):
    """as many users as slots come back for a second turn: each goes on in its own kept session, none takes the session of a user who is not back yet"""
    monkeypatch.setenv("KYOJIN_PC_KEEP", "4")
    eng, url = serve(4, delay=0.002)
    base = [c * 300 for c in "abcd"]

    def wave(prompts):
        got = {}
        ts = [threading.Thread(target=lambda i=i, p=p: got.__setitem__(i, call(url + "/v1/chat/completions", body(p, 12)))) for i, p in enumerate(prompts)]
        [t.start() for t in ts]; [t.join(30) for t in ts]
        return [got[i][1] for i in range(len(prompts))]
    wave(base)
    turn2 = [b + "next" for b in base]
    for p, r in zip(turn2, wave(turn2)):
        assert text(r) == ref_text(p + "\nA:", 12) and cached(r) >= 290


def test_rows_beside_decoders_follow_the_last_full_pass(serve, monkeypatch):
    """the mixed budget until a pass was timed, then what PASS_GAP_S allows up to a full prompt pass and to the free memory; nobody decodes: a full pass"""
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 40)
    monkeypatch.setattr("kyojin_core.server.batch_engine.prefill_budget", lambda backend=None, measured=False: 200)
    eng, _ = serve(4)
    from types import SimpleNamespace as NS
    from kyojin_core.engine.scheduler import PASS_GAP_S
    room = [10 ** 6]
    monkeypatch.setattr(eng, "_vram_rows", lambda rows, n_dec=0: min(rows, room[0]))
    dec, s = NS(s=NS(ids=[0] * 5), off=5, nxt=7), NS()
    for took, rows in ((None, 39), (PASS_GAP_S / 2, 79), (PASS_GAP_S / 100, 199), (PASS_GAP_S, 199), (5 * PASS_GAP_S, 39)):
        if took is not None:
            eng._long_gate.passed([(s, eng._long_gate.wanted, 10 ** 4)], took)
        assert eng._mix_rows([dec], 40) == rows, took
    room[0] = 16
    assert eng._mix_rows([dec], 40) == 16 == eng._long_gate.asked                    # a prompt of 17 rows takes several passes now
    room[0] = 10 ** 6
    lane = lambda n, off=0: NS(s=NS(ids=[0] * n), off=off, nxt=None)
    for waiting, rows in (([], 200), ([lane(80), lane(100)], 200), ([lane(150), lane(110, 10)], 250), ([lane(150), lane(101)], 200)):   # a short rest goes along
        monkeypatch.setattr(eng, "_lanes", lambda: waiting)
        assert eng._mix_rows([], 40) == rows


@pytest.mark.parametrize("hidden", [0, 1, 3])
def test_a_stream_reads_its_first_text_before_the_next_prompt_pass(serve, monkeypatch, hidden):
    """a reply whose first tokens show nothing (they open its format) is not left behind the next slice of another prompt"""
    monkeypatch.setattr("kyojin_core.server.batch_engine.mix_budget", lambda backend=None: 40)
    monkeypatch.setattr("kyojin_core.server.batch_engine.prefill_budget", lambda backend=None, measured=False: 40)
    monkeypatch.setattr("kyojin_core.engine.scheduler.PASS_GAP_S", 20.0)               # the limit of the wait: time enough on a busy machine
    monkeypatch.setattr("kyojin_core.engine.request.SHOW_WAIT_S", 10.0)                # and for the stream's thread (its own limit: test_long_read_gate)

    class Opening(TextParser):
        left = hidden

        def feed(self, text, final=False):
            cut = min(self.left, len(text))
            self.left -= cut
            return super().feed(text[cut:]) if text[cut:] else []
    monkeypatch.setattr(FakeFamily, "parser", lambda self, rendered: Opening())
    eng, url = serve(4, delay=0.004)
    behind, real = [], eng._forward_mixed

    def forward(dec, packed):
        behind.extend((ln.s.n_gen, ln.s.handle.shown) for ln in dec if ln.s.handle.shown is not None)
        return real(dec, packed)
    monkeypatch.setattr(eng, "_forward_mixed", forward)
    # the stream and the long prompt must be admitted together, whatever order the two client threads run in (a prompt that is alone is read
    # in one piece): the first engine step is held until both are queued and the stream is marked as one. The toy pool has no device memory to
    # admit against: on a host with a card the guard holds a second request while a running one has not been read, so the stream was read and
    # decoded alone before the long prompt came in (the guard has its own tests: test_vram_admits_*)
    monkeypatch.setattr(eng, "_vram_admits", lambda s: True)
    released, handles, submit, step = threading.Event(), [], eng.submit, eng._step

    def kept(*a, **k):
        handles.append(submit(*a, **k))
        return handles[-1]

    def held():
        if not released.is_set():
            end = time.perf_counter() + 10
            while not (len(handles) == 2 and any(h.shown is False for h in handles)) and time.perf_counter() < end:
                time.sleep(0.001)
            released.set()
        step()
    monkeypatch.setattr(eng, "submit", kept)
    monkeypatch.setattr(eng, "_step", held)
    long = threading.Thread(target=call, args=(url + "/v1/chat/completions", body("x" * 400, 4)))
    long.start()
    c, raw = call(url + "/v1/chat/completions", body("go", 30, stream=True))
    long.join(30)
    assert c == 200 and behind and all(shown for _, shown in behind)
    assert min(n for n, _ in behind) == hidden + 1                                   # no round more than it takes


def test_drafter_taps_are_part_of_a_pass_peak_not_growth(serve, monkeypatch):
    """a pass that hands its rows' taps to a drafter is still a sample of the bytes a row takes (unmeasured, the rows stay at a guess), taps included"""
    from types import SimpleNamespace as NS
    from kyojin_core.engine.scheduler import UnifiedRoundMixin
    eng, _ = serve(2)
    MIB = 2 ** 20

    def forward(self, dec, packed):
        self.pool._last_taps[901], self._mixed_vg = NS(nbytes=136 * MIB), (1000 * MIB, (1140 * MIB, 1500 * MIB), 0)
        return {}, []
    monkeypatch.setattr(UnifiedRoundMixin, "_forward_mixed", forward)
    monkeypatch.setattr(eng, "_encode_ahead", lambda packed: None)
    eng._kv_per, eng._dr_kv_per, eng._kv_fixed, eng._row_bytes, eng._step_peaks = 1024.0, 0.0, 0, 0.0, {}
    assert eng._forward_mixed([], [(NS(sid=901), [0] * 2048, False)]) == ({}, [])
    a0, after, marks = eng._mixed_vg
    eng._vram_end(a0, 2048, after, marks)
    assert eng._row_bytes == 496 * MIB / 2048
    eng.pool._last_taps.clear()


def test_the_memory_of_the_kept_sessions_is_walked_once_per_length(serve, monkeypatch):
    """the requests of a wave ask for the bytes of all the sessions one after the other: a session that did not move is not walked again"""
    eng, _ = serve(3)
    walked = []
    monkeypatch.setattr(eng, "_kv_rows", lambda sid: walked.append(sid) or (1.0, len(walked), 0))
    eng.pool.sess[901], eng.pool.sess[902] = {"pos": 5, "ex": None}, {"pos": 7, "ex": None}
    first = eng._held(901), eng._held(902)
    assert (eng._held(901), eng._held(902)) == first and walked == [901, 902]
    eng.pool.sess[901]["pos"] = 6
    assert eng._held(901)[0][1] == 3 and eng._held(902) == first[1] and walked == [901, 902, 901]
    eng.pool.sess.pop(901), eng.pool.sess.pop(902)


def test_token_index_rows_are_billed_per_row():
    """a token index grows with the length on axis 0: per row, not a fixed state of the size one session happens to have (a mark views it: no copy)"""
    torch = pytest.importorskip("torch")
    from kyojin_core.server.batch_vram import session_kv_rows

    st = {"ikbuf": torch.zeros(256, 1024, dtype=torch.float16), "n": 100}
    sess = {"ex": SimpleNamespace(state={"idx": st})}
    assert session_kv_rows(sess) == (2048.0, 256, 0)


@pytest.mark.parametrize("free, left, admitted", [(100, [1, 2, 3], True),        # it fits: nothing goes
                                                  (50, [1, 2], True),           # the session of another prefix goes, every holder stays
                                                  (40, [1], True),              # short: the other holder goes, the best source stays
                                                  (10, [], False)])             # not even beside the source alone: all go, the request waits
def test_admission_gives_up_the_other_holders_of_a_prefix_only_when_short(free, left, admitted):
    """a later wave finds the sessions of the earlier one: all the holders of its prefix are kept while the others make room"""
    from kyojin_core.engine import kv_budget

    kept = [1, 2, 3]                                                    # 3 holds another prefix; 1 is the best source of this one, 2 the next
    ops = kv_budget.NoRoom(0, 4)
    ops.free = lambda: free + 10 * (3 - len(kept))
    ops.kept, ops.spare, ops.in_place, ops.drop_kept = lambda: len(kept), lambda: [1, 2], lambda: False, kept.clear

    def evict(spare):
        gone = next((k for k in reversed(kept) if k not in spare), None)
        if gone is not None:
            kept.remove(gone)
        return gone is not None
    ops.evict_one = evict
    assert kv_budget.admit_ladder(60, 55, 60, 0, 0, 0, ops) is admitted
    assert kept == left


def test_vram_admits_spares_every_holder_of_the_prefix_best_first(monkeypatch):
    from kyojin_core.engine import kv_budget
    import kyojin_core.server.batch_engine as BE

    eng = BatchGraphEngine(BPool(4, 0.0), ctx=4096, slots=4, log=lambda *a: None)
    monkeypatch.setattr(BE, "_rt", lambda: SimpleNamespace(accel=lambda: True, mem_info=lambda: (0, 24 << 30), empty_cache=lambda: None))
    monkeypatch.setattr(kv_budget, "admit_unmeasured", lambda *a: None)
    seen = []
    monkeypatch.setattr(kv_budget, "admit_bytes", lambda *a, ops, **k: seen.append(ops.spare()) or True)
    eng.prefix.ranked = lambda ids, need: [(9, [7, ids]), (5, [3, ids])]
    assert eng._vram_admits(SimpleNamespace(ids=[0] * 10, max_new=10)) and seen == [[7, 3]]
