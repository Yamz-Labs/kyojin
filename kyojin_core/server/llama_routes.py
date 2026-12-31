# SPDX-License-Identifier: MIT
"""V1-compatible routes, one implementation for every engine (no mlx, no torch):

    POST /completion          llama.cpp native completion (V1 tools/qwen, tools/glm serve.py): prompt used verbatim (no chat template), the
                              native reply fields out (content, tokens_cached, tokens_predicted, stop_type, ...); SSE for stream=true
                              (data: {"content": piece, "stop": false} ... then the final object with "stop": true, no [DONE], as llama.cpp)
    POST /apply-template      llama.cpp: {messages, tools?, ...} -> {"prompt": the text a /v1/chat/completions request would be fed}
    GET|POST /admin/knobs     V1 face of /admin/flags (same gate: KYOJIN_ADMIN_FLAGS=1 and a loopback peer, else 404). POST {NAME: value | null}
                              sets / unsets flags between two requests and answers {"effective": {...}, "prefix_cache_reset": bool}; GET {"effective"}.
                              A real change drops the engine's cached prompt prefixes (RAM) and re-traces it; /admin/flags does the same.
    POST /admin/reset-prefix-cache[?disk=1]  same gate: drop the cached prompt prefixes (RAM; the disk tier too with disk=1), no request in flight

The completion runs through the same /v1/completions path (http.Handler._completion_run): same queue, sampling law, stop strings, timings."""
from __future__ import annotations

from ..chat import ChatError

N_PREDICT_DEFAULT = 128           # V1: n_predict absent / <= 0 -> 128, capped at 8192
N_PREDICT_MAX = 8192
PASS = ("temperature", "top_p", "top_k", "min_p", "seed", "ignore_eos", "stream", "presence_penalty", "frequency_penalty", "repeat_penalty", "repetition_penalty", "repeat_last_n", "penalty_last_n",
        "typical_p", "tfs_z", "mirostat", "dry_multiplier", "xtc_probability")   # sampling keys go through the server's own law (unknown values: 400 by name)


UNSUPPORTED = ("json_schema", "grammar")      # llama.cpp constraints of /completion this server does not enforce: a 200 would ignore them


# ------------------------------------------------------------------------------------------------ /completion
def completion_body(body) -> dict:
    """llama.cpp /completion body -> the /v1/completions body the server runs (ChatError = 400 naming the field)"""
    if not isinstance(body, dict):
        raise ChatError("body must be a JSON object")
    for key in UNSUPPORTED:
        if body.get(key) not in (None, ""):
            raise ChatError(f"{key} is not supported on /completion: use /v1/chat/completions with response_format for a JSON schema")
    prompt = body.get("prompt")
    ok_ids = isinstance(prompt, list) and prompt and all(isinstance(t, int) and not isinstance(t, bool) for t in prompt)
    if not (isinstance(prompt, str) and prompt) and not ok_ids:
        raise ChatError("prompt must be a non-empty string (or an array of token ids)")
    n = body.get("n_predict", N_PREDICT_DEFAULT)
    if n is not None and (isinstance(n, bool) or not isinstance(n, int)):
        raise ChatError("n_predict must be an integer")
    n = N_PREDICT_DEFAULT if not n or n <= 0 else min(n, N_PREDICT_MAX)
    stops = body.get("stop")
    if stops is not None:
        stops = [stops] if isinstance(stops, str) else stops
        if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
            raise ChatError("stop must be a string or a list of strings")
        stops = [s for s in stops if s] or None
    if body.get("cache_prompt") is not None and not isinstance(body["cache_prompt"], bool):
        raise ChatError("cache_prompt must be boolean")
    sub = {"prompt": prompt, "max_tokens": n}
    if stops:
        sub["stop"] = stops
    for k in PASS:
        if body.get(k) is not None:
            sub[k] = body[k]
    return sub


def stream_piece(text: str) -> dict:
    return {"content": text or "", "stop": False}


def final(app, rid: str, created: int, body: dict, content: str, stats: dict, n_comp: int, timings: dict, finish: str, stop_word, stream: bool) -> dict:
    """the llama.cpp / V1 final object (non-streamed reply, or the last SSE event of a stream: content "" there, the pieces came before)"""
    stop_type = "word" if stop_word else ("limit" if finish == "length" else ("eos" if finish == "stop" else "none"))
    return {"id": rid, "object": "completion", "created": created, "model": app.model_id,
            "content": "" if stream else content, "stop": True,
            "tokens_cached": int(stats.get("cached_tokens", 0)), "tokens_evaluated": int(stats.get("prompt_tokens", 0)),
            "tokens_predicted": int(n_comp), "cache_prompt": body.get("cache_prompt", True) is not False,
            "stopped_eos": stop_type == "eos", "stopped_limit": stop_type == "limit",
            "stopped_word": stop_word or None, "stopping_word": stop_word or "", "stop_type": stop_type,
            "truncated": False, "timings": timings}


# ------------------------------------------------------------------------------------------------ /apply-template
def apply_template(app, body) -> dict:
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list) or not body["messages"]:
        raise ChatError("messages must be a non-empty array")
    return {"prompt": app.render(body).prompt}


# ------------------------------------------------------------------------------------------------ /admin/knobs
def _text(name, v):
    if v is None:
        return None
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, (int, float, str)):
        return str(v)
    raise ValueError(f"knob {name}: values must be strings, numbers, booleans or null")


def knobs_get() -> dict:
    from . import admin_flags
    return {"effective": admin_flags.current()}


def knobs_post(app, body) -> dict:
    """V1 POST /admin/knobs: validate everything, then (between two requests: engine.run_exclusive) set / unset; a real change re-traces the
    engine's compiled programs (on_flags_changed, as /admin/flags) and drops its cached prompt prefixes when the engine can
    (reset_prefix_cache): prefixes prefilled under the old value must not feed the new one. ValueError -> 400, nothing changed."""
    from . import admin_flags
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object {knob: value}")
    values = {k: _text(k, v) for k, v in body.items()}
    bad = sorted(k for k in values if not isinstance(k, str) or not admin_flags.allowed(k))
    if bad:
        raise ValueError("unknown knob(s): " + ", ".join(map(str, bad)))
    req = {"set": {k: v for k, v in values.items() if v is not None}, "unset": [k for k, v in values.items() if v is None]}
    box = flags_change(app.engine, req)                                # check (409) first, then apply between two requests
    return {"effective": box["after"], "prefix_cache_reset": bool(box["reset"])}


def flags_change(eng, req) -> dict:
    """/admin/knobs and /admin/flags: refuse a knob this server cannot apply live (NeedsRestart -> 409, nothing changed), then apply between two
    requests (engine.run_exclusive); on a real change optionally drop the engine's cached prompt prefixes (RAM; reset_prefix_cache, default True)
    and re-trace / re-warm its compiled programs (on_flags_changed) when needed (light flags skip rebuild in <1 ms).
    box: out (apply's answer), before, after, reset, rebuilt, rebuild_s."""
    import time
    from . import admin_flags
    box = {}
    want_reset = req.get("reset_prefix_cache", True) if isinstance(req, dict) else True
    if not isinstance(want_reset, bool):
        raise ValueError("reset_prefix_cache must be boolean")
    rebuild_opt = req.get("rebuild") if isinstance(req, dict) else None
    if rebuild_opt not in (None, "auto", True, False):
        raise ValueError("rebuild must be 'auto', true, or false")
    admin_flags.check(req, eng)

    def change():
        box["before"] = admin_flags.current()
        box["out"] = admin_flags.apply(req, eng)                       # validates every value before touching the environment
        box["after"] = admin_flags.current()
        box["reset"] = bool(want_reset) and box["after"] != box["before"] and eng.has_prefix_cache
        if box["reset"]:
            eng.reset_prefix_cache()
        return box

    eng.run_exclusive(change)
    changed_keys = box["out"].get("live") or []
    if rebuild_opt is False and admin_flags.bench_enabled():
        do_rebuild = False
    elif rebuild_opt is True:
        do_rebuild = bool(changed_keys)
    elif rebuild_opt == "auto" or admin_flags.bench_enabled():
        do_rebuild = admin_flags.needs_rebuild(changed_keys, eng)
    else:
        do_rebuild = bool(changed_keys)                                # legacy KYOJIN_ADMIN_FLAGS=1 default: always notify engine
    box["rebuilt"] = False
    box["rebuild_s"] = 0.0
    if box["after"] != box["before"] and do_rebuild:
        t0 = time.perf_counter()
        eng.on_flags_changed()
        box["rebuilt"] = True
        box["rebuild_s"] = round(time.perf_counter() - t0, 4)
    return box


def reset_post(app, disk: bool) -> dict:
    """POST /admin/reset-prefix-cache[?disk=1]: drop the cached prompt prefixes (RAM; the disk tier too with disk=1), no request in flight"""
    if not app.engine.has_prefix_cache:
        raise ValueError("this engine keeps no prompt prefix cache")
    return {"prefix_cache_reset": True, "disk": bool(disk), "dropped": app.engine.reset_prefix_cache(disk=bool(disk))}
