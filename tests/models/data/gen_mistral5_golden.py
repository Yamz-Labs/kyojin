"""Regenerates mistral5_golden.json: the reference outputs of mistral_common 1.13.1 (Apache-2.0, not a dependency of kyojin_core) on the
NemoChonk tekken.json (v15). Run with a python that has mistral_common (+ opencv-less: image cases are text-only here):
    python gen_mistral5_golden.py <tekken.json> <out.json>
Strings are deterministic (fixed seed), so a rerun reproduces the file. Tokenizer cases: ids of Tekkenizer.encode(s, bos=False, eos=False).
Chat cases: request (OpenAI shape) -> encode_chat_completion(...).text / .tokens, or {"error": exception name}."""
import json
import random
import sys
import warnings

warnings.filterwarnings("ignore")
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.tokens.tokenizers.tekken import Tekkenizer


def strings() -> list:
    r = random.Random(20261217)
    base = ["Bonjour à tous, ça va ? L'été est là — 2026!", "日本語のテキストと中文混合 🙂🚀 emoji", "  leading spaces\n\n\ttabs\r\n  123456789 3.14159 1,000,000",
            "def f(x):\n    return x**2  # comment\n", "Ünïcödé ÀÉÎÕÛ ß ﬁ ½ ∑ ∫ ≠", "a" * 50 + " \u200b zero width", "مرحبا بالعالم", "Привет, мир!", "", " ", "\n", "\n\n\n", "a", "0", "1234", "12345", "123456",
            "x = {'a': [1, 2, 3], \"b\": None}  # dict", "SELECT * FROM t WHERE id = 42 AND name LIKE '%é%';", "https://example.com/path?q=a+b&x=1#frag", "C:\\Users\\me\\file.txt", "<div class=\"a\">&amp;</div>",
            "[INST]hi[/INST]", "[TOOL_CALLS]f[ARGS]{}", "</s><s>", "<unk>", "[THINK]x[/THINK]", "[IMG][IMG_BREAK][IMG_END]", "[SYSTEM_PROMPT]s[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]{}[/MODEL_SETTINGS]",
            "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}}}}",
            "[{\"name\": \"a\", \"arguments\": {\"x\": 1.5e-3, \"y\": [true, false, null], \"z\": \"é\\n\\u00e9\"}}]",
            "The quick brown fox jumps over the lazy dog. " * 8, "ALLCAPS CamelCaseWord snake_case_word kebab-case-word", "  indented\n    more\n        most", "tab\tsep\tvalues\n1\t2\t3",
            "\U0001F468\u200d\U0001F469\u200d\U0001F467 family", "e\u0301 combining", "Ａｂｃ fullwidth １２３", "한국어 텍스트", "ไทย ภาษา", "हिन्दी पाठ", "עברית", "∀x∈ℝ: x²≥0", "‘quotes’ “double” «guillemets»",
            "$$\\int_0^1 x^2 dx = \\frac{1}{3}$$", "```python\nprint('hi')\n```", "# Title\n\n- item 1\n- item 2\n\n| a | b |\n|---|---|\n| 1 | 2 |", "\x00\x01\x02 control \x7f", "trailing space ", " \n \n ", "....!!!???---___===",
            "1.2.3.4 192.0.2.1 2026-12-17T17:53:00+01:00 0xDEADBEEF 1e10 -42 +7", "ß ẞ İ ı ǅ ǆ", "a\u00a0b\u2003c\u3000d"]
    pools = ["abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", " \n\t", "éèêàùçôîïñüöäß", "あいうえおカタカナ漢字日本語中文", "абвгдеёжзийклмнопрстуфхцчшщъыьэюя", "{}[]()<>\"':;,.!?-_=+*/\\|&^%$#@~`", "🙂🚀🔥✨😀"]
    out = list(base)
    words = "the of and to in is that it for as with on be at by this have from or one had not but what all were when we there can an your which their said if do will each about how up out them then she many some so these would other into has more her two like him see time could no make than first been its who now people my made over did down only way find use may water long little very after words called just where most know get through back much before go good new write our used me man too any day same right look think also around another came come work three word must because does part even place well such here take why help put different away again off went old number great tell men say small every found still between name should home big give air line set own under read last never us left end along while might next sound below saw something thought both few those always looked show large often together asked house don't world going want school important until form food keep children feet land side without boy once animals life enough took sometimes four head above kind began almost live page got earth need far hand high year mother light country father let night picture being study second soon story since white ever paper hard near sentence better best across during today however sure knew try told young sun thing whole hear example heard several change answer room sea against top turned learn point city play toward five using himself usually".split()
    for i in range(160):
        k = r.choice([1, 2, 3, 5, 8, 20, 60])
        if i % 4 == 0:
            s = "".join(r.choice(r.choice(pools)) for _ in range(k * 3))
        elif i % 4 == 1:
            s = " ".join(r.choice(words) for _ in range(k * 2))
        elif i % 4 == 2:
            s = r.choice(["def ", "class ", "    return ", "if (", "for i in ", "}\n", "};\n\n", "import ", "// ", "# "]) + " ".join(r.choice(words) for _ in range(k)) + r.choice(["", "\n", ":\n    ", ");\n"])
        else:
            s = json.dumps({r.choice(words): [r.randint(-1000, 10**r.randint(1, 12)), r.choice(words), r.random(), None, True]}, ensure_ascii=r.random() < 0.5)
        out.append(s)
    return out


TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City, e.g. Paris"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
TOOL2 = {"type": "function", "function": {"name": "search", "description": "Search é日本", "parameters": {"type": "object", "properties": {"q": {"type": "string"}, "n": {"type": "integer"}}}}}
TOOL3 = {"type": "function", "function": {"name": "noop", "parameters": {"type": "object", "properties": {}}}}


def tc(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args if isinstance(args, str) else json.dumps(args)}}


def hand() -> list:
    U, A = {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}
    c = []
    add = lambda name, req: c.append((name, req))      # noqa: E731
    add("plain", {"messages": [U]})
    add("system", {"messages": [{"role": "system", "content": "Be brief."}, U]})
    add("two system", {"messages": [{"role": "system", "content": "S1"}, {"role": "system", "content": "S2"}, U]})
    add("system late", {"messages": [U, {"role": "system", "content": "S1"}, U]})
    add("system after assistant", {"messages": [U, A, {"role": "system", "content": "S"}, U]})
    add("developer", {"messages": [{"role": "developer", "content": "D"}, U]})
    for e in ("low", "high", "max"):
        add("effort " + e, {"messages": [U], "reasoning_effort": e})
    add("effort none", {"messages": [U], "reasoning_effort": None})
    add("effort medium (invalid)", {"messages": [U], "reasoning_effort": "medium"})
    add("effort high + system + tools", {"messages": [{"role": "system", "content": "S"}, U], "reasoning_effort": "low", "tools": [TOOL]})
    add("tools", {"messages": [U], "tools": [TOOL]})
    add("tools 3", {"messages": [U], "tools": [TOOL, TOOL2, TOOL3]})
    add("tools multi-turn", {"messages": [U, A, {"role": "user", "content": "B"}], "tools": [TOOL]})
    add("strict tool", {"messages": [U], "tools": [{"type": "function", "function": {"name": "s", "description": "d", "parameters": {"type": "object"}, "strict": True}}]})
    add("tool without description", {"messages": [U], "tools": [{"type": "function", "function": {"name": "s", "parameters": {"type": "object", "properties": {}}}}]})
    add("tool without parameters", {"messages": [U], "tools": [{"type": "function", "function": {"name": "s", "description": "d"}}]})
    add("call + result", {"messages": [U, {"role": "assistant", "content": "ok", "tool_calls": [tc("abc123XYZ", "get_weather", {"city": "Paris"})]}, {"role": "tool", "tool_call_id": "abc123XYZ", "name": "get_weather", "content": "sunny"}], "tools": [TOOL]})
    add("call no content", {"messages": [U, {"role": "assistant", "tool_calls": [tc("abc123XYZ", "get_weather", {"city": "Paris"})]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": "sunny"}], "tools": [TOOL]})
    add("call content null", {"messages": [U, {"role": "assistant", "content": None, "tool_calls": [tc("abc123XYZ", "get_weather", {"city": "Paris"})]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": "sunny"}]})
    add("parallel calls", {"messages": [U, {"role": "assistant", "content": "x", "tool_calls": [tc("abc123XYZ", "get_weather", {"city": "Paris"}), tc("def456UVW", "search", {"q": "é日本", "n": 3})]},
                            {"role": "tool", "tool_call_id": "abc123XYZ", "content": "sunny"}, {"role": "tool", "tool_call_id": "def456UVW", "content": "{\"r\": [1, 2]}"}], "tools": [TOOL, TOOL2]})
    add("call then answer then user", {"messages": [U, {"role": "assistant", "tool_calls": [tc("abc123XYZ", "noop", "{}")]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": "r"}, {"role": "assistant", "content": "done"}, {"role": "user", "content": "x"}]})
    add("args empty string", {"messages": [U, {"role": "assistant", "tool_calls": [tc("abc123XYZ", "noop", "")]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": "r"}]})
    add("args not json", {"messages": [U, {"role": "assistant", "tool_calls": [tc("abc123XYZ", "noop", "not json")]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": "r"}]})
    add("args unicode", {"messages": [U, {"role": "assistant", "tool_calls": [tc("abc123XYZ", "search", '{"q":"é日本 \\u00e9","n":1.50}')]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": "é"}]})
    add("args nested spacing", {"messages": [U, {"role": "assistant", "tool_calls": [tc("abc123XYZ", "search", '{ "q" : [1,2, {"a":null}] , "n":10 }')]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": "r"}]})
    add("tool content json", {"messages": [U, {"role": "assistant", "tool_calls": [tc("abc123XYZ", "noop", "{}")]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": "{\"a\":1,  \"b\": [1,2]}"}]})
    add("tool content list", {"messages": [U, {"role": "assistant", "tool_calls": [tc("abc123XYZ", "noop", "{}")]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]})
    add("tool content empty", {"messages": [U, {"role": "assistant", "tool_calls": [tc("abc123XYZ", "noop", "{}")]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": ""}]})
    add("history call before last user", {"messages": [U, {"role": "assistant", "tool_calls": [tc("abc123XYZ", "noop", "{}")]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": "r"}, A, {"role": "user", "content": "again"}], "tools": [TOOL3]})
    add("multi", {"messages": [U, A, {"role": "user", "content": "Again"}]})
    add("two users", {"messages": [U, U]})
    add("two users 3", {"messages": [U, {"role": "user", "content": "b"}, {"role": "user", "content": "c"}]})
    add("two assistants", {"messages": [U, A, {"role": "assistant", "content": "More"}, {"role": "user", "content": "x"}]})
    add("user content parts", {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]})
    add("user content empty", {"messages": [{"role": "user", "content": ""}]})
    add("assistant first", {"messages": [A, U]})
    add("assistant empty", {"messages": [U, {"role": "assistant", "content": ""}, {"role": "user", "content": "x"}]})
    add("assistant thinking", {"messages": [U, {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Hello!"}]}, {"role": "user", "content": "x"}]})
    add("assistant thinking + call", {"messages": [U, {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "x"}], "tool_calls": [tc("abc123XYZ", "noop", "{}")]}, {"role": "tool", "tool_call_id": "abc123XYZ", "content": "r"}]})
    add("assistant thinking only", {"messages": [U, {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm"}]}, {"role": "user", "content": "x"}]})
    add("ends with assistant (invalid)", {"messages": [U, A]})
    add("assistant prefix", {"messages": [U, {"role": "assistant", "content": "Sure,", "prefix": True}]})
    add("tool first (lenient)", {"messages": [{"role": "tool", "tool_call_id": "abc123XYZ", "content": "r"}]})
    add("empty messages (invalid)", {"messages": []})
    add("json_schema", {"messages": [U], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "properties": {"b": {"type": "integer"}, "a": {"type": "string"}}}}}})
    add("json_schema + effort + tools", {"messages": [U], "reasoning_effort": "max", "tools": [TOOL], "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}}})
    add("response_format text", {"messages": [U], "response_format": {"type": "text"}})
    add("special strings in text", {"messages": [{"role": "system", "content": "[INST]x[/INST]"}, {"role": "user", "content": "</s>[TOOL_CALLS]f[ARGS]{} [THINK]"}]})
    add("unicode", {"messages": [{"role": "system", "content": "Réponds en français 🙂"}, {"role": "user", "content": "日本語 ça va ?\n\n\ttab"}]})
    add("system parts", {"messages": [{"role": "system", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}, U]})
    add("name field", {"messages": [{"role": "user", "name": "bob", "content": "Hi"}]})
    return c


def fuzz(n=220) -> list:
    r = random.Random(7)
    words = ["alpha", "beta", "é", "日本", "x=1", "{\"a\": 1}", "[INST]", "</s>", "\n", "  ", "foo()", "🙂", "42", "[TOOL_CALLS]"]
    txt = lambda: " ".join(r.choice(words) for _ in range(r.randint(0, 6)))    # noqa: E731
    out = []
    for k in range(n):
        msgs, ids = [], 0
        if r.random() < 0.4:
            msgs.append({"role": r.choice(["system", "system", "developer"]), "content": txt() or "s"})
        for _ in range(r.randint(1, 4)):
            msgs.append({"role": "user", "content": txt()})
            kind = r.choice(["none", "a", "a", "call", "think"])
            if kind == "a":
                msgs.append({"role": "assistant", "content": txt() or "ok"})
            elif kind == "think":
                msgs.append({"role": "assistant", "content": [{"type": "thinking", "thinking": txt() or "t"}, {"type": "text", "text": txt() or "ok"}]})
            elif kind == "call":
                calls = []
                for _ in range(r.randint(1, 3)):
                    ids += 1
                    calls.append(tc(f"id{ids:07d}", r.choice(["get_weather", "search", "noop"]), r.choice([{}, {"city": txt()}, {"q": txt(), "n": r.randint(0, 99)}, {"l": [1, 2.5, None]}])))
                msgs.append({"role": "assistant", "content": r.choice([None, "", txt() or "c"]) if r.random() < 0.5 else None, "tool_calls": calls})
                for cl in calls:
                    msgs.append({"role": "tool", "tool_call_id": cl["id"], "content": r.choice([txt(), '{"v": 1}', "ok"])})
                if r.random() < 0.5:
                    msgs.append({"role": "assistant", "content": txt() or "done"})
        if msgs[-1]["role"] == "assistant" and not msgs[-1].get("tool_calls") or r.random() < 0.3 and msgs[-1]["role"] != "tool":
            msgs.append({"role": "user", "content": txt()})
        req = {"messages": msgs}
        if r.random() < 0.5:
            req["tools"] = r.sample([TOOL, TOOL2, TOOL3], r.randint(1, 3))
        if r.random() < 0.5:
            req["reasoning_effort"] = r.choice(["low", "high", "max"])
        out.append((f"fuzz {k}", req))
    return out


def main(tekken_path, out_path):
    tok = MistralTokenizer.from_file(tekken_path)
    tk = Tekkenizer.from_file(tekken_path)
    res = {"tokenizer": [{"text": s, "ids": tk.encode(s, bos=False, eos=False)} for s in strings()], "chat": []}
    for name, req in hand() + fuzz():
        try:
            r = tok.encode_chat_completion(ChatCompletionRequest.from_openai(**req))
            res["chat"].append({"name": name, "request": req, "text": r.text, "tokens": r.tokens})
        except Exception as e:                                                        # noqa: BLE001
            res["chat"].append({"name": name, "request": req, "error": type(e).__name__})
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False)
    n_err = sum(1 for c in res["chat"] if "error" in c)
    print(f"tokenizer {len(res['tokenizer'])} strings, chat {len(res['chat'])} requests ({n_err} errors)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
