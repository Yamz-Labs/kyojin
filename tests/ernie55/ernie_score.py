"""Scorer of the 35 ERNIE tool prompts, same rule as phase3/score.py (names + normalised arguments equal, order free; a plain answer must contain its substrings),
over a message {"content", "tool_calls": [{"function": {"name", "arguments": json str}}]} as the server returns it."""
import json


def norm(v):
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)): return float(v)
    if isinstance(v, str): return v.strip().casefold()
    if isinstance(v, list): return [norm(x) for x in v]
    if isinstance(v, dict): return {k: norm(x) for k, x in sorted(v.items())}
    return v


def key(name, args): return json.dumps([name, norm(args)], sort_keys=True, ensure_ascii=False)


def score(case, msg):
    """-> {"id", "pass", "why"}"""
    res = {"id": case["id"], "pass": False, "why": ""}
    try:
        got = sorted(key(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in (msg.get("tool_calls") or []))
    except Exception as e:                                       # noqa: BLE001
        res["why"] = f"format: {type(e).__name__}: {e}"[:200]
        return res
    exp = sorted(key(c["name"], c["arguments"]) for c in case["expect"]["calls"])
    if got != exp:
        res["why"] = "calls differ"
        return res
    if not exp:
        ct = (msg.get("content") or "").casefold()
        miss = [s for s in case["expect"].get("contains", []) if s.casefold() not in ct]
        if miss or not ct.strip():
            res["why"] = f"answer lacks {miss}"
            return res
    res["pass"] = True
    return res
