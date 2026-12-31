#!/usr/bin/env python3
"""Build the squashed public tree from the allow-list tools/public_export.txt, into a LOCAL directory, then check it.

    python tools/public_export.py OUT --author "Name <email>" [--ref HEAD] [--list tools/public_export.txt]
                                  [--check PATH_TO_public_check.sh | --no-public-check] [--message "..."]

Steps: the files of --ref (git ls-files) that the allow-list keeps are written with `git archive` into OUT (new or empty), renamed
where the list says `src -> dst`; OUT becomes a fresh git repo with ONE commit (no history, no remote). Then two checks run over every
exported file: the external public check script (--check or $PUBLIC_CHECK) and the code guard below, scan_tree (absolute
home paths, the private work directory, home-relative scratch trees, agent tags). Exit 0 only when both are clean.
This script never pushes and adds no remote: publishing is a separate, human step.

Allow-list syntax: one path or glob per line (a directory keeps everything under it), `!pattern` drops matches again (later lines win),
`src -> dst` exports one file under another name, `#` comments."""
from __future__ import annotations

import argparse
import fnmatch
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WORKDIR = "hermes" + "-work"                                             # split so this file does not match itself
GUARD = re.compile(r"/(home|Users)/[a-z][\w.-]*/|~/" + WORKDIR + r"|\$HOME/" + WORKDIR + r"|\bOpus #\d"
                   r"|~/(scratch|lab|kmlx[\w.-]*)\b|\$HOME/(scratch|lab)\b"                      # home-relative developer scratch trees
                   r"|\b(Yan" + r"iss|N" + r"eon|N" + r"EON|FAB" + r"LE)\b|\(ch" + r"ief \d|\bmiss" + r"ion M?\d|DRAFT, not pub" + r"lished"   # names and notes of the team
                   r"|\blead_(rtx|" + "ka" + r"mel|strix|mac)\w*")                             # internal agent lane names
SKIP = (".gz", ".safetensors", ".png", ".jpg", ".npz", ".npy", ".bin", ".so", ".pyc", ".gguf", ".metallib")


def parse_list(text: str):
    """[(kind, pattern, dst)] with kind in keep / drop / rename"""
    rules = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if "->" in line:
            src, dst = (x.strip() for x in line.split("->", 1))
            rules.append(("rename", src, dst))
        elif line.startswith("!"):
            rules.append(("drop", line[1:].strip().rstrip("/"), None))
        else:
            rules.append(("keep", line.rstrip("/"), None))
    return rules


def _match(path: str, pat: str) -> bool:
    return path == pat or path.startswith(pat + "/") or fnmatch.fnmatchcase(path, pat)


def select(files, rules):
    """{src path: dst path} of the exported files (last matching keep / drop rule wins; renames are explicit single files)"""
    out = {}
    for f in files:
        keep = None
        for kind, pat, dst in rules:
            if kind == "rename":
                if f == pat:
                    keep = dst
            elif _match(f, pat):
                keep = f if kind == "keep" else None
        if keep:
            out[f] = keep
    return out


def git(*args, cwd=None, **kw):
    return subprocess.run(["git", *args], cwd=cwd or REPO, check=True, capture_output=True, text=True, **kw).stdout


def export(out_dir: str, ref: str, mapping: dict, repo: str | None = None) -> None:
    repo = repo or REPO
    os.makedirs(out_dir, exist_ok=True)
    if os.listdir(out_dir):
        raise SystemExit(f"{out_dir} is not empty: pick a new directory (the export never overwrites)")
    srcs = sorted(mapping)
    for i in range(0, len(srcs), 500):                                  # bounded argv
        arch = subprocess.run(["git", "archive", "--format=tar", ref, "--", *srcs[i:i + 500]], cwd=repo, check=True, capture_output=True)
        subprocess.run(["tar", "-x", "-C", out_dir], input=arch.stdout, check=True)
    for src, dst in mapping.items():
        if dst != src:
            d = os.path.join(out_dir, dst)
            os.makedirs(os.path.dirname(d) or out_dir, exist_ok=True)
            os.replace(os.path.join(out_dir, src), d)
    for dp, dn, fn in os.walk(out_dir, topdown=False):                  # directories emptied by a rename
        if dp != out_dir and not os.listdir(dp):
            os.rmdir(dp)


def squash(out_dir: str, author: str, message: str) -> str:
    name, _, email = author.partition("<")
    name, email = name.strip(), email.rstrip(">").strip()
    if not name or not email:
        raise SystemExit('--author must look like "Name <email>"')
    git("init", "-q", "-b", "main", cwd=out_dir)
    git("add", "-A", cwd=out_dir)
    env = dict(os.environ, GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=email, GIT_COMMITTER_NAME=name, GIT_COMMITTER_EMAIL=email)
    subprocess.run(["git", "-c", "commit.gpgsign=false", "commit", "-q", "-m", message], cwd=out_dir, check=True, env=env)
    if git("remote", cwd=out_dir).strip():
        raise SystemExit("the export repo has a remote: refusing")
    return git("rev-parse", "--short", "HEAD", cwd=out_dir).strip()


def public_check(out_dir: str, script: str) -> list:
    files = [l for l in git("ls-files", cwd=out_dir).splitlines()]
    hits = []
    for i in range(0, len(files), 500):
        r = subprocess.run(["bash", script, *files[i:i + 500]], cwd=out_dir, capture_output=True, text=True)
        if r.returncode != 0:
            hits += [l for l in r.stdout.splitlines() if l.strip() and not l.startswith("PUBLIC CHECK FAILED")]
    return hits


def scan_tree(root, dirs=None):
    """guard hits under root (dirs=None: the whole tree, as tools/public_export.py checks an exported tree)"""
    out = []
    for d in (dirs if dirs is not None else ("",)):
        for dp, dn, fn in os.walk(os.path.join(root, d)):
            dn[:] = [x for x in dn if x not in ("__pycache__", ".git")]
            for f in fn:
                if f.endswith(SKIP):
                    continue
                p = os.path.join(dp, f)
                try:
                    text = open(p, encoding="utf-8").read()
                except (UnicodeDecodeError, OSError):
                    continue
                for i, line in enumerate(text.splitlines(), 1):
                    if GUARD.search(line):
                        out.append(f"{os.path.relpath(p, root)}:{i}: {line.strip()[:100]}")
    return out


def guard(out_dir: str) -> list:
    return scan_tree(out_dir)


def main(argv=None) -> int:
    global REPO
    keep = REPO
    try:
        return _main(argv)
    finally:
        REPO = keep


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="build + check the squashed public tree (local only, never pushed)")
    ap.add_argument("out")
    ap.add_argument("--author", required=True, help='"Name <email>" of the single commit')
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--repo", default=None, help="source checkout (default: the one holding this script)")
    ap.add_argument("--list", default=os.path.join(HERE, "public_export.txt"))
    ap.add_argument("--message", default="Kyojin V2")
    ap.add_argument("--check", default=os.environ.get("PUBLIC_CHECK"), help="public check script (or $PUBLIC_CHECK)")
    ap.add_argument("--no-public-check", action="store_true", help="run the code guard only (the result is then NOT a release candidate)")
    a = ap.parse_args(argv)
    global REPO
    if a.repo:
        REPO = os.path.abspath(a.repo)
    if not os.path.isabs(a.list):
        a.list = os.path.abspath(a.list)
    if not a.no_public_check and not (a.check and os.path.isfile(a.check)):
        raise SystemExit("give --check / $PUBLIC_CHECK (the public check script), or --no-public-check")
    rules = parse_list(open(a.list, encoding="utf-8").read())
    files = git("ls-tree", "-r", "--name-only", a.ref).splitlines()
    mapping = select(files, rules)
    missing = [p for kind, p, _ in rules if (kind == "rename" and p not in files) or (kind == "keep" and not any(_match(f, p) for f in files))]
    if missing:                                                        # a silent skip publishes a tree without a file it was meant to carry
        raise SystemExit(f"allow-list names paths that match no file of {a.ref}: {missing}")
    out = os.path.abspath(a.out)
    export(out, a.ref, mapping)
    sha = squash(out, a.author, a.message)
    print(f"exported {len(mapping)} of {len(files)} files of {a.ref} ({git('rev-parse', '--short', a.ref).strip()}) -> {out} @ {sha} (1 commit, no remote)")
    bad = 0
    if a.no_public_check:
        print("public check: NOT RUN (--no-public-check)")
        bad += 1
    else:
        hits = public_check(out, a.check)
        print(f"public check: {len(hits)} hit(s)")
        for h in hits[:200]:
            print("  " + h)
        bad += bool(hits)
    g = guard(out)
    print(f"code guard: {len(g)} hit(s)")
    for h in g[:200]:
        print("  " + h)
    bad += bool(g)
    print("RESULT:", "CLEAN (local only; publishing needs the owner's go)" if not bad else "NOT CLEAN")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
