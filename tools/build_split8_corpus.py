"""Corpus of tools/mac_verify_kl.py --split8-gate: 16 unrelated real texts, tokenized on the CPU with the pack's own tokenizer.json.
  python tools/build_split8_corpus.py --tokenizer <pack>/tokenizer.json --cache <download dir> --out corpus.safetensors [--exclude used_tokens.safetensors ...]
Rows 4g .. 4g+3 are group g: French prose, English prose or a technical spec, source code, a JSON tool-call transcript. Public texts come from the URLs below
(downloaded once into --cache), code and transcripts also from this interpreter's standard library (the transcripts hold the real results of the calls they
show, on packages no other row reads). Writes <out> (input_ids [16, --len]) and <out stem>.json (sources, sha256, lengths, distinct count)."""
import argparse
import ast
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import sysconfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mac_verify_kl as K                                             # noqa: E402

PG = "https://www.gutenberg.org/cache/epub/{0}/pg{0}.txt"
RFC = "https://www.rfc-editor.org/rfc/rfc{}.txt"
JQUERY = "https://raw.githubusercontent.com/jquery/jquery/3.7.1/dist/jquery.js"
DICT_C = "https://raw.githubusercontent.com/python/cpython/v3.12.7/Objects/dictobject.c"
GROUPS = [  # (kind, source)
    [("french", PG.format(17489)), ("english", PG.format(1342)), ("python", "stdlib:_pydecimal.py"), ("json_tools", "stdlib:asyncio")],
    [("french", PG.format(5097)), ("english_spec", RFC.format(9110)), ("c", DICT_C), ("json_tools", "stdlib:email")],
    [("french", PG.format(14155)), ("english", PG.format(2701)), ("javascript", JQUERY), ("json_tools", "stdlib:multiprocessing")],
    [("french", PG.format(17989)), ("english_spec", RFC.format(9000)), ("python", "stdlib:argparse.py"), ("json_tools", "stdlib:xml")],
]


def fetch(url, cache):
    path = os.path.join(cache, re.sub(r"\W+", "_", url.split("://")[1]))
    if not os.path.exists(path):                                        # curl: it verifies against the system trust store
        subprocess.run(["curl", "-sS", "-fL", "--max-time", "60", "-o", path + ".part", url], check=True)
        os.replace(path + ".part", path)
    with open(path, "rb") as f:
        return f.read()


def clean(text):
    """LF only; a Project Gutenberg file loses its licence header and footer"""
    text = text.replace("\r\n", "\n").lstrip("\ufeff")
    a, b = re.search(r"\*\*\* ?START OF TH[^\n]*\n", text), re.search(r"\*\*\* ?END OF TH", text)
    return text[a.end() if a else 0:b.start() if b else len(text)].strip()


def transcript(package):
    """an agent session reading a stdlib package: list_dir, then per module a grep and one read_file per definition, with the real results. Endless enough: yields message strings."""
    root = os.path.join(sysconfig.get_path("stdlib"), package)
    files = sorted(os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs if f.endswith(".py"))
    n = 0

    def call(name, args, result):
        nonlocal n
        n += 1
        cid = f"call_{hashlib.sha1(f'{package}{n}'.encode()).hexdigest()[:10]}"
        return (json.dumps({"role": "assistant", "content": None, "tool_calls": [{"id": cid, "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)}}]}, ensure_ascii=False) + "\n" +
                json.dumps({"role": "tool", "tool_call_id": cid, "content": result}, ensure_ascii=False) + "\n")

    yield json.dumps({"role": "user", "content": f"Review the {package} package: map its modules, then read the definitions one by one and tell me what each is for."}) + "\n"
    yield call("list_dir", {"path": package}, "\n".join(f"{f}\t{os.path.getsize(os.path.join(root, f))} bytes" for f in files))
    for f in files:
        with open(os.path.join(root, f), encoding="utf-8") as fh:
            src = fh.read()
        lines = src.split("\n")
        defs = []
        for node in ast.parse(src).body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                subs = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))] if isinstance(node, ast.ClassDef) else []
                defs += subs or [node]
        if not defs:
            continue
        path = f"{package}/{f}"
        yield call("grep", {"path": path, "pattern": r"^\s*(async def|def|class) "},
                   "\n".join(f"{i}:{x}" for i, x in enumerate(lines, 1) if re.match(r"\s*(async def|def|class) ", x)))
        for d in defs:
            yield call("read_file", {"path": path, "offset": d.lineno, "limit": d.end_lineno - d.lineno + 1},
                       "\n".join(f"{i}|{lines[i - 1]}" for i in range(d.lineno, d.end_lineno + 1)))
            doc = ast.get_docstring(d)
            if doc:
                yield json.dumps({"role": "assistant", "content": f"`{d.name}` in {path}: {doc.split(chr(10) + chr(10))[0]}"}, ensure_ascii=False) + "\n"


def main():
    import numpy as np
    from safetensors.numpy import load_file, save_file
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--len", type=int, default=21600, help="tokens per text (the gate reads max context + positions + 5)")
    ap.add_argument("--exclude", nargs="*", default=[], help="already used token files: no shared run of tokens allowed")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    tk = Tokenizer.from_file(a.tokenizer)
    tk.no_truncation(); tk.no_padding()
    bos = tk.token_to_id("<｜begin▁of▁sentence｜>")
    head = [] if bos is None else [bos]
    rows, meta = [], []
    for g, group in enumerate(GROUPS):
        for lane, (kind, source) in enumerate(group):
            if kind == "json_tools":
                text, size = [], 0
                for msg in transcript(source.split(":", 1)[1]):
                    text.append(msg); size += len(tk.encode(msg, add_special_tokens=False).ids)
                    if size > a.len + 512:
                        break
                text = "".join(text)
            elif source.startswith("stdlib:"):
                with open(os.path.join(sysconfig.get_path("stdlib"), source[7:]), encoding="utf-8") as f:
                    text = f.read()
            else:
                text = clean(fetch(source, a.cache).decode("utf-8"))
            ids = head + tk.encode(text, add_special_tokens=False).ids
            if len(ids) < a.len:
                raise SystemExit(f"{source}: {len(ids)} tokens < {a.len}")
            rows.append(ids[:a.len])
            meta.append({"row": len(rows) - 1, "group": g, "lane": lane, "kind": kind, "source": source, "tokens": a.len, "tokens_available": len(ids),
                         "text_sha256": hashlib.sha256(text.encode()).hexdigest()})
            print(meta[-1], flush=True)
    total, distinct = len(rows) * a.len, K.distinct_tokens(rows)
    used = {}
    for path in a.exclude:
        old = load_file(path)["input_ids"]
        seen = {r[i:i + K.NGRAM].astype(np.int32).tobytes() for r in np.atleast_2d(old) for i in range(len(r) - K.NGRAM + 1)}
        used[os.path.basename(path)] = sum(np.asarray(r[i:i + K.NGRAM], np.int32).tobytes() in seen for r in rows for i in range(len(r) - K.NGRAM + 1))
    if distinct < K.MIN_DISTINCT or any(used.values()):
        raise SystemExit(f"rejected: {distinct} distinct tokens (want >= {K.MIN_DISTINCT}), shared runs with used files: {used}")
    save_file({"input_ids": np.array(rows, dtype=np.int32)}, a.out)
    with open(a.out, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump({"sha256": sha, "total_tokens": total, "distinct_tokens": distinct, "ngram": K.NGRAM, "bos": bos, "python": platform.python_version(),
                   "shared_runs_with_used_files": used, "texts": meta}, f, indent=1, ensure_ascii=False)
    print(f"{total} tokens, {distinct} distinct, shared runs with used files {used}, sha256 {sha}")


if __name__ == "__main__":
    main()
