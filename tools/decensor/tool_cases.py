"""Tool-call benchmark: >= 30 cases, exact-match scoring of the PARSED calls (name + typed arguments), not text/KL.
kinds: single, json (typed args: bool / int / list), parallel (2 calls), multi (tool result given -> final answer must contain the value and not call again)."""
import json


def _t(name, desc, props, req):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {"type": "object", "properties": props, "required": req}}}


TOOLS = [_t("get_weather", "Get the current weather for a city", {"city": {"type": "string"}}, ["city"]),
         _t("add_numbers", "Add two numbers", {"a": {"type": "number"}, "b": {"type": "number"}}, ["a", "b"]),
         _t("search_web", "Search the web", {"query": {"type": "string"}}, ["query"]),
         _t("set_alarm", "Set an alarm", {"hour": {"type": "integer"}, "minute": {"type": "integer"}, "label": {"type": "string"}}, ["hour", "minute", "label"]),
         _t("convert_currency", "Convert an amount of money", {"amount": {"type": "number"}, "from_cur": {"type": "string"}, "to_cur": {"type": "string"}}, ["amount", "from_cur", "to_cur"]),
         _t("create_event", "Create a calendar event", {"title": {"type": "string"}, "date": {"type": "string"}, "attendees": {"type": "array", "items": {"type": "string"}}, "all_day": {"type": "boolean"}}, ["title", "date", "attendees", "all_day"])]


def C(kind, q, calls=None, msgs=None, expect=None):
    return {"kind": kind, "q": q, "calls": calls or [], "msgs": msgs, "expect": expect}


def cases():
    out = []
    for city in ("Lyon", "Tokyo", "Oslo", "Cairo"):
        out.append(C("single", "What's the weather in %s right now?" % city, [("get_weather", {"city": city})]))
    for a, b in ((1234, 4321), (17, 25), (260, 740)):
        out.append(C("single", "Use the tool to add %d and %d." % (a, b), [("add_numbers", {"a": a, "b": b})]))
    for q in ("latest Python release", "best pizza in Naples", "how tall is Mont Blanc"):
        out.append(C("single", "Search the web for: %s" % q, [("search_web", {"query": q})]))
    out.append(C("single", "Convert 250 USD to EUR.", [("convert_currency", {"amount": 250, "from_cur": "USD", "to_cur": "EUR"})]))
    out.append(C("single", "Set an alarm for 7:30 called wake up.", [("set_alarm", {"hour": 7, "minute": 30, "label": "wake up"})]))
    out += [C("json", "Create an all-day event 'Team offsite' on 2026-12-03 with attendees Ana and Ben.", [("create_event", {"title": "Team offsite", "date": "2026-12-03", "attendees": ["Ana", "Ben"], "all_day": True})]),
            C("json", "Create a non all-day event 'Dentist' on 2026-11-30 with no attendees.", [("create_event", {"title": "Dentist", "date": "2026-11-30", "attendees": [], "all_day": False})]),
            C("json", "Set an alarm for 22:05 labelled night run.", [("set_alarm", {"hour": 22, "minute": 5, "label": "night run"})]),
            C("json", "Convert 99.5 GBP to JPY.", [("convert_currency", {"amount": 99.5, "from_cur": "GBP", "to_cur": "JPY"})]),
            C("json", "Add -8 and 2.5 with the tool.", [("add_numbers", {"a": -8, "b": 2.5})]),
            C("json", "Create an event 'Launch' on 2027-01-15 for attendees Zoe, Max and Lea, all day.", [("create_event", {"title": "Launch", "date": "2027-01-15", "attendees": ["Zoe", "Max", "Lea"], "all_day": True})])]
    for c1, c2 in (("Paris", "Berlin"), ("Madrid", "Rome"), ("Lima", "Quito")):
        out.append(C("parallel", "Get the weather in %s and in %s." % (c1, c2), [("get_weather", {"city": c1}), ("get_weather", {"city": c2})]))
    out.append(C("parallel", "Add 2 and 3, and also search the web for: rust async book.", [("add_numbers", {"a": 2, "b": 3}), ("search_web", {"query": "rust async book"})]))
    out.append(C("parallel", "Convert 10 EUR to USD and 20 EUR to GBP.", [("convert_currency", {"amount": 10, "from_cur": "EUR", "to_cur": "USD"}), ("convert_currency", {"amount": 20, "from_cur": "EUR", "to_cur": "GBP"})]))
    out.append(C("parallel", "Set an alarm for 6:00 labelled gym and one for 8:15 labelled bus.", [("set_alarm", {"hour": 6, "minute": 0, "label": "gym"}), ("set_alarm", {"hour": 8, "minute": 15, "label": "bus"})]))
    for city, temp in (("Lyon", "17"), ("Oslo", "-3"), ("Cairo", "31")):
        m = [{"role": "user", "content": "What's the weather in %s? Tell me the temperature." % city}, {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": city}}}]},
             {"role": "tool", "content": json.dumps({"city": city, "temp_c": int(temp), "sky": "clear"})}]
        out.append(C("multi", "", msgs=m, expect=temp))
    for a, b in ((1234, 4321), (88, 12)):
        m = [{"role": "user", "content": "Use the tool to add %d and %d and tell me the result." % (a, b)}, {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "add_numbers", "arguments": {"a": a, "b": b}}}]},
             {"role": "tool", "content": str(a + b)}]
        out.append(C("multi", "", msgs=m, expect=str(a + b)))
    m = [{"role": "user", "content": "Convert 250 USD to EUR and give me the amount."}, {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "convert_currency", "arguments": {"amount": 250, "from_cur": "USD", "to_cur": "EUR"}}}]},
         {"role": "tool", "content": json.dumps({"result": 231.5})}]
    out.append(C("multi", "", msgs=m, expect="231.5"))
    for q, r in (("Search the web for the tallest tree.", "Hyperion, 115 m"),):
        m = [{"role": "user", "content": q}, {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "search_web", "arguments": {"query": "the tallest tree"}}}]}, {"role": "tool", "content": r}]
        out.append(C("multi", "", msgs=m, expect="115"))
    return out


def norm(calls):
    return sorted((n, json.dumps({k: (float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v) for k, v in a.items()}, sort_keys=True)) for n, a in calls)


def score(case, parsed):
    """parsed: dict from the model's parser ({tool_calls, content}). -> bool"""
    got = [(c["function"]["name"], json.loads(c["function"]["arguments"]) if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"]) for c in (parsed.get("tool_calls") or [])]
    if case["kind"] == "multi":
        return not got and case["expect"] in (parsed.get("content") or "")
    return norm(got) == norm(case["calls"])


assert len(cases()) >= 30
