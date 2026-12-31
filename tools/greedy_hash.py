"""greedy-N served determinism probe: python greedy_hash.py <port> <out.json> [n] -- temperature 0 completions of fixed prompts, texts saved for diffing"""
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 64
P = ["The capital of France is", "Write a Python function that reverses a linked list.", "Explain in two sentences why the sky is blue.", "List the first twelve prime numbers, comma separated."]
res = []
for p in P:
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": n}).encode()
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=600)
    j = json.load(r); m = j["choices"][0]["message"]
    res.append({"p": p, "text": (m.get("reasoning_content") or m.get("reasoning") or "") + "|" + (m.get("content") or ""), "n": j["usage"]["completion_tokens"]})
json.dump(res, open(out, "w"), indent=1)
print([r["n"] for r in res])
