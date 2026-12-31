# SPDX-License-Identifier: MIT
"""GET /metrics: Prometheus text format with the llama.cpp metric names (V1 parity: tools/*/serve_metrics.py, contributor @nobert).

Counters accumulate when a request ends (the HTTP layer calls observe / failed / cancelled with the engine's done stats, the same numbers as
the reply's usage + timings and /v1/stats); the gauges requests_processing, requests_deferred, kv_cache_usage_ratio, the oldest running
request and the device memory are read live at scrape (engine.status()). The kyojin:* metrics have no llama.cpp counterpart. A value the
engine does not report is left out of the body. The HTTP server is threaded: every mutation holds the lock. No torch, no mlx."""
from __future__ import annotations

import threading
import time

GIB = 2 ** 30
CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# (name, type, help) in the order the body renders them (the V1 list).
METRICS = [
    ("llamacpp:prompt_tokens_total", "counter", "Total prompt tokens"),
    ("llamacpp:prompt_tokens_cached_total", "counter", "Total prompt tokens reused from cache"),
    ("llamacpp:prompt_seconds_total", "counter", "Prompt process time"),
    ("llamacpp:tokens_predicted_total", "counter", "Total tokens generated"),
    ("llamacpp:tokens_predicted_seconds_total", "counter", "Predict process time"),
    ("llamacpp:n_tokens_max", "counter", "Largest observed n_tokens."),
    ("llamacpp:spec_decode_num_drafts_total", "counter", "Total speculative verification rounds"),
    ("llamacpp:spec_decode_num_draft_tokens_total", "counter", "Total draft tokens proposed"),
    ("llamacpp:spec_decode_num_accepted_tokens_total", "counter", "Total draft tokens accepted"),
    ("llamacpp:prompt_tokens_seconds", "gauge", "Prompt processing speed in tokens per second"),
    ("llamacpp:predicted_tokens_seconds", "gauge", "Generation speed in tokens per second"),
    ("llamacpp:requests_processing", "gauge", "Number of admitted requests, including cache preparation"),
    ("llamacpp:requests_deferred", "gauge", "Number of requests waiting for a session"),
    ("llamacpp:kv_cache_usage_ratio", "gauge", "In-flight prompt and generated tokens over sessions times context; excludes retained cache"),
    ("kyojin:requests_total", "counter", "Finished requests"),
    ("kyojin:requests_failed_total", "counter", "Requests that ended in an engine error"),
    ("kyojin:requests_cancelled_total", "counter", "Requests the client cancelled, while queued or while running"),
    ("kyojin:queue_seconds_total", "counter", "Time the finished requests waited for a session"),
    ("kyojin:first_token_seconds_total", "counter", "Time the finished requests took from their start to the first token"),
    ("kyojin:oldest_request_age_seconds", "gauge", "Run time of the oldest running request, 0 when none runs"),
    ("kyojin:start_time_seconds", "gauge", "Unix time the server began to serve, after the model loaded"),
    ("kyojin:sessions", "gauge", "Sessions (slots) the server can run at once"),
    ("kyojin:context_tokens", "gauge", "Context length of one session in tokens"),
    ("kyojin:gpu_memory_allocated_bytes", "gauge", "Device memory held by tensors of this process"),
    ("kyojin:gpu_memory_peak_bytes", "gauge", "Peak device memory held by tensors of this process"),
]
INFO = ("kyojin:info", "gauge", "Constant 1; the labels name the Kyojin version, the engine build, the backend and the model")
FINISH = ("kyojin:finish_reasons_total", "counter", "Finished requests by the stop reason the server reports")


def fmt(v) -> str:
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:.6f}"


def label(value) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def version() -> str:
    try:
        from importlib.metadata import version as v
        return v("kyojin-core")
    except Exception:                                                  # noqa: BLE001  (a source tree without an install)
        return "unknown"


def _session_int(slot: dict, name: str) -> int:
    """a running request's session counter; 0 before the engine took it (handle None) or when the engine does not report it"""
    try:
        return int(getattr(getattr(slot["handle"], "session", None), name, 0) or 0)
    except (TypeError, ValueError):
        return 0


class Metrics:
    def __init__(self, model: str | None = None):
        self.lock = threading.Lock()
        self.model = model
        self.start_time = time.time()
        self.c = {k: 0.0 for k in ("prompt", "cached", "prompt_s", "predicted", "predicted_s", "n_tokens_max", "drafts", "draft_tokens",
                                   "accepted", "plain", "requests", "failed", "cancelled", "queue_s", "first_token_s")}
        self.prompt_tps = self.predicted_tps = 0.0                     # the last finished request's speeds (llama.cpp semantics)
        self.finish: dict[str, int] = {}
        self.running: dict[int, dict] = {}
        self.serial = 0
        self.unfinished = 0                                            # tokens of replies that ended without observe (client gone, error)

    # ---------------------------------------------------------------- request life
    def begin(self) -> dict:
        """a request starts: its slot (the HTTP layer sets slot["handle"] once the engine took it)"""
        with self.lock:
            self.serial += 1
            slot = {"id": self.serial, "t": time.perf_counter(), "handle": None}
            self.running[slot["id"]] = slot
            return slot

    def end(self, slot) -> None:
        with self.lock:
            if self.running.pop(slot["id"], None) is not None:
                self.unfinished += _session_int(slot, "n_gen")

    def live(self) -> dict:
        """the counters /v1/stats shows (/ui, kyojin top): finished replies plus the running ones, so the speed moves during a reply"""
        now = time.perf_counter()
        with self.lock:
            running = list(self.running.values())
            done = self.c["predicted"] + self.unfinished
            prompt, cached, prefill = self.c["prompt"], self.c["cached"], self.prompt_tps
        rate = 0.0
        for slot in running:
            n, t = _session_int(slot, "n_gen"), getattr(getattr(slot["handle"], "session", None), "t_first", None)
            done += n
            if n > 1 and t and now > t:
                rate += (n - 1) / (now - t)
        t = self.totals()                                              # speculation of the finished replies, under the names /ui and top read
        return {"completion_tokens": int(done), "decode_tok_s": round(rate, 1), "prompt_tokens": int(prompt), "cached_tokens": int(cached),
                "prefill_tok_s": round(prefill, 1), "active_requests": len(running),
                "spec_rounds": t["spec_steps"], "spec_drafted": t["spec_drafted"], "spec_accepted": t["spec_accepted"]}

    def totals(self) -> dict:
        """/v1/stats telemetry: cumulative counters of the finished replies. spec_steps = speculative rounds, plain_steps = generated tokens
        that neither a spec round nor the prefill produced (n - 1 - rounds - accepted per reply). A bench takes before / after deltas."""
        with self.lock:
            c = self.c
            return {"replies": int(c["requests"]), "spec_steps": int(c["drafts"]), "plain_steps": int(c["plain"]),
                    "spec_drafted": int(c["draft_tokens"]), "spec_accepted": int(c["accepted"])}

    def observe(self, stats: dict, n_completion: int, finish: str | None = None, slot: dict | None = None) -> None:
        """one finished request: the engine's done stats (prompt_tokens, cached_tokens, queue_s, ttft_s, total_s, spec counters)"""
        p, cached = int(stats.get("prompt_tokens") or 0), int(stats.get("cached_tokens") or 0)
        q, ttft, tot = float(stats.get("queue_s") or 0.0), float(stats.get("ttft_s") or 0.0), float(stats.get("total_s") or 0.0)
        pre, gen = max(ttft - q, 0.0), max(tot - ttft, 0.0)
        rounds = int(stats.get("spec_rounds") or 0)
        with self.lock:
            c = self.c
            if slot is not None:                                       # same lock as the add: a reader never counts this reply twice
                self.running.pop(slot["id"], None)
            c["requests"] += 1
            c["prompt"] += p
            c["cached"] += cached
            c["prompt_s"] += pre
            c["predicted"] += n_completion
            c["predicted_s"] += gen
            c["n_tokens_max"] = max(c["n_tokens_max"], p + n_completion)
            c["drafts"] += rounds
            c["draft_tokens"] += int(stats.get("draft_n") or 0) if rounds else 0
            c["accepted"] += int(stats.get("draft_n_accepted") or 0) if rounds else 0
            c["plain"] += max(0, n_completion - 1 - rounds - (int(stats.get("draft_n_accepted") or 0) if rounds else 0))
            c["queue_s"] += q
            c["first_token_s"] += max(ttft - q, 0.0)
            if pre > 0:
                self.prompt_tps = (p - cached) / pre
            if gen > 0:
                self.predicted_tps = max(n_completion - 1, 0) / gen     # the reply's predicted_per_second (the first token belongs to the prefill)
            if finish:
                self.finish[str(finish)] = self.finish.get(str(finish), 0) + 1

    def failed(self) -> None:
        with self.lock:
            self.c["failed"] += 1

    def cancelled(self) -> None:
        with self.lock:
            self.c["cancelled"] += 1

    # ---------------------------------------------------------------- scrape
    def render(self, engine=None, ident: dict | None = None) -> bytes:
        try:
            st = engine.status() if engine is not None else {}
        except Exception:                                              # noqa: BLE001  (a scrape never fails on a busy / dying engine)
            st = {}
        ctx = engine.ctx if engine is not None else None
        sessions = st.get("slots") or st.get("sessions")
        now = time.perf_counter()
        with self.lock:
            c = dict(self.c)
            running = list(self.running.values())
            finish = dict(self.finish)
            ptps, gtps = self.prompt_tps, self.predicted_tps
        live = 0
        for slot in running:
            live += _session_int(slot, "n_prompt") + _session_int(slot, "n_gen")
        num = lambda k: st.get(k) if isinstance(st.get(k), (int, float)) and not isinstance(st.get(k), bool) else None   # noqa: E731
        busy = [num("prefilling"), num("decoding")]
        values = {
            "llamacpp:prompt_tokens_total": c["prompt"],
            "llamacpp:prompt_tokens_cached_total": c["cached"],
            "llamacpp:prompt_seconds_total": c["prompt_s"],
            "llamacpp:tokens_predicted_total": c["predicted"],
            "llamacpp:tokens_predicted_seconds_total": c["predicted_s"],
            "llamacpp:n_tokens_max": c["n_tokens_max"],
            "llamacpp:spec_decode_num_drafts_total": c["drafts"],
            "llamacpp:spec_decode_num_draft_tokens_total": c["draft_tokens"],
            "llamacpp:spec_decode_num_accepted_tokens_total": c["accepted"],
            "llamacpp:prompt_tokens_seconds": ptps,
            "llamacpp:predicted_tokens_seconds": gtps,
            "llamacpp:requests_processing": None if None in busy else sum(busy),
            "llamacpp:requests_deferred": num("waiting"),
            "llamacpp:kv_cache_usage_ratio": live / (sessions * ctx) if sessions and ctx else None,
            "kyojin:requests_total": c["requests"],
            "kyojin:requests_failed_total": c["failed"],
            "kyojin:requests_cancelled_total": c["cancelled"],
            "kyojin:queue_seconds_total": c["queue_s"],
            "kyojin:first_token_seconds_total": c["first_token_s"],
            "kyojin:oldest_request_age_seconds": now - min(s["t"] for s in running) if running else 0.0,
            "kyojin:start_time_seconds": self.start_time,
            "kyojin:sessions": sessions,
            "kyojin:context_tokens": ctx if isinstance(ctx, int) else None,
            "kyojin:gpu_memory_allocated_bytes": None if num("active_gb") is None else num("active_gb") * GIB,
            "kyojin:gpu_memory_peak_bytes": None if num("peak_gb") is None else num("peak_gb") * GIB,
        }
        out = []
        for name, mtype, help_text in METRICS:
            if values[name] is not None:
                out.append(f"# HELP {name} {help_text}\n# TYPE {name} {mtype}\n{name} {fmt(values[name])}\n")
        if finish:
            name, mtype, help_text = FINISH
            out.append(f"# HELP {name} {help_text}\n# TYPE {name} {mtype}\n")
            out.extend(f'{name}{{reason="{label(r)}"}} {n}\n' for r, n in sorted(finish.items()))
        ident = ident or {}
        info = {"version": version(), **({"engine_sha": ident["engine_sha"]} if ident.get("engine_sha") else {}),
                **({"backend": ident["engine_backend"]} if ident.get("engine_backend") else {}), **({"model": self.model} if self.model else {})}
        name, mtype, help_text = INFO
        out.append(f"# HELP {name} {help_text}\n# TYPE {name} {mtype}\n{name}{{{','.join(f'{k}={chr(34)}{label(v)}{chr(34)}' for k, v in info.items())}}} 1\n")
        return "".join(out).encode()
