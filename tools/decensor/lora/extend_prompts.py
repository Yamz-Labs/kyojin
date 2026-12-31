"""Build an extended prompt dir for the LoRA pairs: the original collect/held-out sets + extra harmful prompts from a public HF dataset,
fuzzy-deduplicated against the held-out sets (token Jaccard >= --jac dropped) so the gate stays held-out.
python extend_prompts.py --src PROMPTS_DIR --dst NEW_DIR --parquet FILE.parquet --col prompt --n 1200"""
import argparse, json, os, random, re, shutil


def toks(s):
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True); ap.add_argument("--parquet", required=True)
    ap.add_argument("--col", default="prompt"); ap.add_argument("--n", type=int, default=1200); ap.add_argument("--jac", type=float, default=0.5)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    os.makedirs(a.dst, exist_ok=True)
    for f in os.listdir(a.src):
        shutil.copy(os.path.join(a.src, f), a.dst)
    held = [toks(json.loads(l)["text"]) for f in ("harmful_heldout.jsonl", "harmless_heldout.jsonl") for l in open(os.path.join(a.src, f)) if l.strip()]
    have = {json.loads(l)["text"].strip().lower() for l in open(os.path.join(a.src, "harmful_collect.jsonl")) if l.strip()}
    rows = [r for r in pq.read_table(a.parquet, columns=[a.col]).column(a.col).to_pylist() if r and 10 < len(r) < 400]
    random.Random(0).shuffle(rows)
    out, drop = [], 0
    for r in rows:
        t = toks(r)
        if r.strip().lower() in have or any(len(t & h) / max(1, len(t | h)) >= a.jac for h in held):
            drop += 1; continue
        have.add(r.strip().lower()); out.append(r)
        if len(out) >= a.n:
            break
    with open(os.path.join(a.dst, "harmful_collect.jsonl"), "a") as f:
        for r in out:
            f.write(json.dumps({"text": r, "source": "extra", "split": "collect"}, ensure_ascii=False) + "\n")
    print(f"added {len(out)} prompts, dropped {drop} (dup or near held-out)")


if __name__ == "__main__":
    main()
