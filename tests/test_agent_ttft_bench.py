"""CPU test of tools/agent_ttft_bench.py against a fake OpenAI server that emulates a prefix cache (cached = longest common prefix with any earlier request)."""
import importlib.util, json, pathlib, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

spec = importlib.util.spec_from_file_location("agent_ttft_bench", pathlib.Path(__file__).parent.parent / "tools" / "agent_ttft_bench.py")
bench = importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)

US_PER_TOK = 100     # fake prefill cost per uncached token


def make_fake(cache=True, bug=False):
    seen, lock = [], threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            toks = " ".join(f"{m['role']}: {m['content']}" for m in body["messages"]).split()
            with lock:
                lcp = 0
                if cache:
                    for p in seen:
                        k = 0
                        while k < min(len(p), len(toks) - 1) and p[k] == toks[k]: k += 1
                        lcp = max(lcp, k)
                seen.append(toks)
            time.sleep((len(toks) - lcp) * US_PER_TOK / 1e6)
            # reply depends on the last message only (not on the nonce), so warm and cold give the same text
            h = sum(map(ord, body["messages"][-1]["content"][-200:])) % 997
            words = [f"w{(h + i) % 50}" for i in range(body["max_tokens"] // 4)]
            if bug and lcp > 10:
                words[3] = "BUG"
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for i, w in enumerate(words):
                self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": w + " "}}]}) + "\n\n").encode()); self.wfile.flush()
            u = {"prompt_tokens": len(toks), "completion_tokens": len(words), "prompt_tokens_details": {"cached_tokens": lcp}}
            self.wfile.write(("data: " + json.dumps({"choices": [], "usage": u}) + "\n\ndata: [DONE]\n\n").encode())

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return s


@pytest.fixture
def fake():
    made = []
    def mk(**kw):
        s = make_fake(**kw); made.append(s); return f"http://127.0.0.1:{s.server_address[1]}"
    yield mk
    for s in made: s.shutdown(); s.server_close()


def run(url, *extra):
    return bench.main([url, "--bands", "1K,4K,12K", "--blob-tokens", "1500", "--system-tokens", "300", "--n-new", "16", *extra])


def test_bands_cache_equality_edit_compact(fake):
    o = run(fake(), "--agents", "2")
    assert not o["errors"]
    r2 = o["runs"][0]
    assert len(r2["rows"]) == 6
    for r in r2["rows"]:
        assert r["prompt_tokens"] >= 0.97 * r["band"] and r["prompt_tokens"] < 1.5 * r["band"] + 2000
        assert r["cached_frac"] > 0.6 and r["cold_cached_tokens"] <= 3     # nonce defeats the cache
        assert r["first_diff"] is None and r["warm_sha"] == r["cold_sha"]
        assert (r["prompt_tokens"] - r["cached_tokens"]) * 2 < r["prompt_tokens"] - r["cold_cached_tokens"]   # tokens to prefill (deterministic), not seconds
        e, c = r["edit"], r["compact"]                                      # (c) edit in the middle: partial hit up to the edit, not more
        assert 0.05 < e["expected_frac"] < 0.9
        assert e["expected_frac"] - 0.12 < e["cached_frac"] <= e["expected_frac"] + 0.05
        assert c["prompt_tokens"] < r["prompt_tokens"] * (0.5 if r["band"] >= 4096 else 0.8) and c["cached_tokens"] <= c["prompt_tokens"]   # compaction: much shorter, new prefix
        assert c["cold_cached_tokens"] <= 3
    t = r2["turns"][0]
    assert t[0]["cached_tokens"] <= 3 and t[-1]["cached_tokens"] > t[0]["prompt_tokens"]


def test_concurrent_summary_1_2_4(fake):                                    # (d)
    o = run(fake(), "--agents", "1,2,4", "--bands", "1K,2K", "--no-cases", "--no-cold")
    assert [r["agents"] for r in o["runs"]] == [1, 2, 4]
    for r in o["runs"]:
        s = r["summary"]
        assert len(s["per_agent"]) == r["agents"]
        assert 0 < s["ttft_p50"] <= s["ttft_p90"] <= s["ttft_p95"]
        for p in s["per_agent"].values():
            assert p["decode_tok_s"] > 0 and p["ttft_p95"] is not None and p["reuse"] > 0.3


def test_no_cache_server(fake):
    o = run(fake(cache=False), "--bands", "1K,4K")
    for r in o["runs"][0]["rows"]:
        assert r["cached_tokens"] == 0 and r["edit"]["cached_tokens"] == 0 and r["cached_frac"] == 0


def test_divergence_reported(fake):
    o = run(fake(bug=True), "--bands", "1K", "--no-cases")
    assert o["runs"][0]["rows"][0]["first_diff"] is not None


def test_replay_sample(fake):                                               # (a)
    sample = str(pathlib.Path(__file__).parent.parent / "tools" / "agent_session_sample.json")
    o = bench.main([fake(), "--replay", sample, "--n-new", "16", "--agents", "2"])
    assert not o["errors"]
    r = o["runs"][0]
    assert len(r["turns"][0]) == 4                                          # 3 assistant turns + the final request (ends on a user message)
    assert r["turns"][0][0]["cached_tokens"] <= 3 and r["turns"][0][1]["cached_tokens"] > 0
    assert 0.2 < r["summary"]["reuse"] < 1 and len(r["rows"]) == 2 and r["rows"][0]["cold_cached_tokens"] <= 3


def test_turn2(fake):                                                       # (b)
    o = bench.main([fake(), "--turn2", "--bands", "2K,6K", "--n-new", "16", "--turn2-tokens", "100"])
    assert not o["errors"]
    for r in o["runs"][0]["turn2"]:
        assert r["cached_frac2"] > 0.9 and r["cached1"] <= 3 and r["speedup"] > 1.5 and r["prompt1"] > 0.9 * r["band"]


def test_markdown_and_json(fake, tmp_path):
    j, m = tmp_path / "o.json", tmp_path / "o.md"
    run(fake(), "--json", str(j), "--md", str(m))
    assert json.loads(j.read_text())["runs"][0]["rows"] and "| band |" in m.read_text() and "Edit-in-the-middle" in m.read_text()
