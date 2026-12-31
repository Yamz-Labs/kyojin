# SPDX-License-Identifier: MIT
"""--default-temperature / --default-top-p / --default-top-k / --default-min-p / --default-max-tokens: the server's request defaults when a
request omits the key (V1 flags).

Precedence, per key: the request's own key > --default-* > the pack's generation_config.json (temperature / top_p / top_k / min_p, any family,
server/pack_config.py) > greedy. from_args() builds the App.defaults dict; app.parse_sampling reads the request's own value first, then this dict.
/health and the load banner show each key's effective value and source. check() parses an empty request with these defaults once at startup, so a bad value stops the
server by name instead of failing every request."""
from __future__ import annotations

FLAGS = (("temperature", float), ("top_p", float), ("top_k", int), ("min_p", float), ("presence_penalty", float), ("frequency_penalty", float),
         ("repetition_penalty", float), ("repeat_last_n", int))


def add_args(ap) -> None:
    ap.add_argument("--default-temperature", type=float, default=None, help="temperature when a request omits it (default: the pack's generation_config.json, else 0 = greedy)")
    ap.add_argument("--default-top-p", type=float, default=None, help="top_p when a request omits it (default: the pack's, else 1 = off)")
    ap.add_argument("--default-top-k", type=int, default=None, help="top_k when a request omits it (default: the pack's, else 0 = off)")
    ap.add_argument("--default-min-p", type=float, default=None, help="min_p when a request omits it (default: the pack's, else 0 = off)")
    ap.add_argument("--default-presence-penalty", type=float, default=None, help="presence_penalty when a request omits it (default: 0 = off; OpenAI: -2..2)")
    ap.add_argument("--default-frequency-penalty", type=float, default=None, help="frequency_penalty when a request omits it (default: 0 = off; OpenAI: -2..2)")
    ap.add_argument("--default-repetition-penalty", type=float, default=None, help="repetition_penalty when a request omits it (default: 1 = off)")
    ap.add_argument("--default-repeat-last-n", type=int, default=None, help="penalty window in context tokens, prompt included (default: 256; -1 = whole context, 0 = generated tokens only)")
    ap.add_argument("--default-max-tokens", type=int, default=None, metavar="N",
                    help="reply budget when a request omits max_tokens, thinking included unless thinking is off and hidden (default: the room left in the context)")


NEUTRAL = {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0, "repeat_last_n": 256}


def from_args(a, pack: dict | None = None) -> dict:
    """App.defaults. Per key: --default-* flag > the pack's generation_config.json (pack_config.sampling) > greedy (temperature 0).
    The request's own keys win over all of them (app.parse_sampling)."""
    return resolve(a, pack)[0]


def resolve(a, pack: dict | None = None):
    """-> (defaults, sources): sources[key] = "flag" | "pack" | "greedy" for each FLAGS key"""
    pack = pack or {}
    d: dict = {}
    src: dict = {}
    for key, _ in FLAGS:
        v = getattr(a, "default_" + key, None)  # duck: argparse namespace of an older caller may lack the flag
        if v is not None:
            d[key], src[key] = v, "flag"
        elif key in pack:
            d[key], src[key] = pack[key], "pack"
        else:
            src[key] = "greedy"
    d.setdefault("temperature", 0.0)
    mt = getattr(a, "default_max_tokens", None)  # duck: argparse namespace of an older caller may lack the flag
    if mt is not None:
        d["max_tokens"] = mt
    return d, src


def effective(defaults: dict, sources: dict) -> dict:
    """{key: {"value", "source"}} for /health and the load banner"""
    return {k: {"value": defaults.get(k, NEUTRAL[k]), "source": sources.get(k, "greedy")} for k, _ in FLAGS}


def banner(eff: dict) -> str:
    return "[kyojin] sampling defaults (request > flag > pack > greedy): " + ", ".join(f"{k}={v['value']} ({v['source']})" for k, v in eff.items())


def for_pack(a, *pack_dirs, log=print):
    """the server's defaults for this pack: the first generation_config.json found among pack_dirs is the pack layer. A pack key the
    request parser refuses is dropped alone, with one notice line (a server never stops on its pack's sampling block). -> (defaults, effective)"""
    from kyojin_core.server import pack_config
    pk = {}
    for d in pack_dirs:
        if d and (pk := pack_config.sampling(pack_config.read(d), log=log)):
            break
    for key in list(pk):
        if bad := check({key: pk[key]}):
            log(f"[kyojin] the pack's generation_config.json {key}={pk.pop(key)!r} is ignored ({bad.removeprefix('--default-*: ')})")
    d, src = resolve(a, pk)
    eff = effective(d, src)
    log(banner(eff))
    return d, eff


def sources_of(defaults: dict) -> dict:
    """sources when the caller built the defaults by hand (tests, tools): a set key is a flag, the rest greedy"""
    return {k: ("flag" if k in defaults and not (k == "temperature" and defaults[k] == 0.0) else "greedy") for k, _ in FLAGS}


def check(defaults: dict) -> str | None:
    """None, or why these defaults are refused (the message of the 400 every request would get)"""
    from kyojin_core.chat import ChatError
    from kyojin_core.server.app import parse_sampling
    try:
        parse_sampling({}, defaults)
    except ChatError as e:
        return f"--default-*: {e}"
    mt = defaults.get("max_tokens")
    if mt is not None and (isinstance(mt, bool) or not isinstance(mt, int) or mt < 1):
        return f"--default-max-tokens must be a positive integer, got {mt!r}"
    return None
