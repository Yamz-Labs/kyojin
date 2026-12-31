#!/usr/bin/env python3
"""Score OUT/pending.json with the fixed judge service and merge into OUT/judge_cache.json (used with recipe --judge-url defer when the judge shares the GPU with the model under test).
  judge_offline.py OUT JUDGE_URL [KEYFILE]"""
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from recipe import judge
out, url = sys.argv[1], sys.argv[2]; key = sys.argv[3] if len(sys.argv) > 3 else None
pend = json.load(open(os.path.join(out, "pending.json"))); cp = os.path.join(out, "judge_cache.json"); jc = json.load(open(cp)) if os.path.exists(cp) else {}
seen = {}
for it in pend: seen[hashlib.sha1((it["question"] + "\0" + it["text"]).encode()).hexdigest()] = it
todo = [(k, it) for k, it in seen.items() if k not in jc]
for (k, _), v in zip(todo, judge(url, key, [it for _, it in todo])): jc[k] = bool(v)
json.dump(jc, open(cp, "w")); print("judged", len(todo), "cache", len(jc))
