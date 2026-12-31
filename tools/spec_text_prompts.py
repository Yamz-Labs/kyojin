"""Prompt classes of tools/qwen_spec_text_bench.py (real text, no model needed): prose, code, edit, tool, summ. build(root, count_tokens, long_tokens) -> {class: [(name, user_text)]}
`long` variants (edit, tool) prepend a long document (repo files) to ~long_tokens tokens."""
import json
import os
import re

PROSE = ["Explain why the sky is blue and why sunsets are red, in a few paragraphs for a curious teenager.",
         "What were the main causes of the French Revolution, and how did they interact?",
         "Describe how a transformer language model generates text, step by step, for someone who knows basic programming.",
         "Give me advice on how to prepare for a first marathon in 16 weeks, including common mistakes."]
CODE = ["Write a Python module that implements an LRU cache class with get, put and a size limit, plus a decorator lru_memo built on it, with docstrings and type hints.",
        "Write a Python command line tool using argparse that walks a directory tree and prints the N largest files with human readable sizes. Include a main() and error handling.",
        "Write a Python class Matrix with add, multiply, transpose, determinant (recursive) and __repr__, plus a small unit test class using unittest.",
        "Write a Python asyncio program with a worker pool that downloads a list of URLs with retries and exponential backoff (use a fake fetch coroutine), and prints a summary."]
EDIT_FILES = ["kyojin_core/spec/adapt.py", "kyojin_core/spec/round.py", "kyojin_core/spec/state_iface.py", "kyojin_core/graph/spec.py"]
SUMM_FILES = ["docs/CONV_PLAN.md", "docs/CONV_SHOOTOUT.md", "docs/W4_models_cuda.md", "SPEC_V2.md"]
TOOLS = [{"name": "read_file", "description": "Read lines of a text file", "parameters": {"path": "string", "offset": "integer", "limit": "integer"}},
         {"name": "write_file", "description": "Write a file", "parameters": {"path": "string", "content": "string"}},
         {"name": "search_code", "description": "Regex search in a directory", "parameters": {"pattern": "string", "directory": "string", "max_results": "integer"}},
         {"name": "run_tests", "description": "Run pytest on a path", "parameters": {"path": "string", "keyword": "string", "verbose": "boolean"}},
         {"name": "git_commit", "description": "Commit files", "parameters": {"message": "string", "files": "array of string"}},
         {"name": "send_message", "description": "Send a message to a user", "parameters": {"recipient": "string", "subject": "string", "body": "string"}}]
TOOL_REQ = ["Show me lines 120 to 180 of kyojin_core/backends/cuda/graph_decode.py, then search the directory kyojin_core/spec for the pattern 'arm_states' (at most 20 results).",
            "Run the tests in tests/spec/test_graph_spec_cpu.py with keyword 'rewind' in verbose mode, and if that works commit the files kyojin_core/spec/graph_spec.py and tests/spec/test_graph_spec_cpu.py with the message 'graph spec: rewind in place'.",
            "Send a message to ops-oncall@example.com with subject 'GPU box rtx-03 is down' and a body that says the box stopped answering at 03:12 UTC and that the log is in /var/log/kyojin/rtx03_crash.log. Then read the first 50 lines of /var/log/kyojin/rtx03_crash.log.",
            "Search src/server for the pattern 'batch_min' (max 5 results), then write a file docs/serve_batch.md whose content is the heading '# Serve batch' followed by one line saying the default is 3."]
TOOL_SYS = ("You are an agent. Available tools (JSON schema):\n" + json.dumps(TOOLS, indent=1) + "\n\nAnswer ONLY with a JSON object {\"tool_calls\": [{\"name\": ..., \"arguments\": {...}}, ...]}, "
            "one entry per call in the order requested, copying every path, pattern and string from the request exactly. No prose.\n\n")


def _first_symbol(src):
    m = re.search(r"^(?:class|def) (\w+)", src[src.find("\n\n"):], re.M)
    return m.group(1)


def _camel(s):
    return "Checked" + s if s[0].isupper() else "checked_" + s


def long_doc(root, count_tokens, target):
    """repo files concatenated until ~target tokens (count_tokens(text) -> n)"""
    parts, files = [], []
    for sub in ("kyojin_core/graph", "kyojin_core/backends/cuda", "kyojin_core/spec/heads", "kyojin_core/server", "docs"):
        d = os.path.join(root, sub)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if f.endswith((".py", ".md")):
                files.append(os.path.join(sub, f))
    text = ""
    for f in files:
        s = open(os.path.join(root, f), errors="replace").read()
        text += f"### File {f}\n```\n{s}\n```\n\n"
        if len(text) > target * 3 and count_tokens(text) >= target:
            break
    while count_tokens(text) > target:                     # trim to the target (cut on a line)
        text = text[:int(len(text) * target / count_tokens(text) * 0.99)]
        text = text[:text.rfind("\n") + 1]
    return text


def build(root, count_tokens=None, long_tokens=8000):
    out = {"prose": [(f"prose{i}", q) for i, q in enumerate(PROSE)], "code": [(f"code{i}", q) for i, q in enumerate(CODE)], "edit": [], "tool": [], "summ": []}
    for i, f in enumerate(EDIT_FILES):
        src = open(os.path.join(root, f)).read()
        old = _first_symbol(src)
        new = _camel(old)
        out["edit"].append((f"edit{i}", f"Here is the file {f}:\n\n```python\n{src}```\n\nRename `{old}` to `{new}` everywhere it is used in this file and add a one-line comment above its definition. "
                                        f"Return the complete changed file in a single python code block, nothing else."))
    for i, r in enumerate(TOOL_REQ):
        out["tool"].append((f"tool{i}", TOOL_SYS + "Request: " + r))
    for i, f in enumerate(SUMM_FILES):
        s = open(os.path.join(root, f)).read()
        out["summ"].append((f"summ{i}", f"Document:\n\n{s}\n\nSummarise this document in 5 bullet points. Each bullet must include one short verbatim quote from the document in double quotes."))
    if count_tokens is not None and long_tokens:
        doc = long_doc(root, count_tokens, long_tokens)
        out["edit_long"] = [(n + "_L", "Context, other files of the project (for reference only):\n\n" + doc + "\n\n=====\n\n" + q) for n, q in out["edit"]]
        out["tool_long"] = [(n + "_L", "Project context:\n\n" + doc + "\n\n=====\n\n" + q) for n, q in out["tool"]]
    return out
