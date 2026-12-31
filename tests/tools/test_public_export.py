"""tools/public_export.py (the squashed public tree, built and checked locally) and the root conftest's parity-skip summary."""
import importlib.util
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


PE = _load("public_export_t", os.path.join(ROOT, "tools", "public_export.py"))


def test_allow_list_rules():
    rules = PE.parse_list("a\n!*/__pycache__/*   # no bytecode\n# comment\n\ntools/\n!tools/*_job.py\ntools/keep_job.py\ndocs/R.md -> README.md\n")
    files = ["a/x.py", "a/__pycache__/x.pyc", "ab/y.py", "tools/t.py", "tools/run_job.py", "tools/keep_job.py", "docs/R.md", "docs/int.md"]
    assert PE.select(files, rules) == {"a/x.py": "a/x.py", "tools/t.py": "tools/t.py", "tools/keep_job.py": "tools/keep_job.py",
                                       "docs/R.md": "README.md"}          # 'a' is not 'ab'; later lines win; renames are explicit


LIST = os.path.join(ROOT, "packaging", "public_export.txt")


@pytest.mark.skipif(not os.path.exists(LIST), reason="the list stays on the private branches")
def test_the_real_list_publishes_the_readme_and_every_file_it_links():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    if files == [""]:
        pytest.skip("a copy of the tree without its git repository")
    rules = PE.parse_list(open(LIST).read())
    out = PE.select([f for f in files if f], rules)
    assert out["README.md"] == "README.md" and list(out.values()).count("README.md") == 1
    links = {l for l in re.findall(r"\]\(([^)#\s]+)", open(os.path.join(ROOT, "README.md")).read()) if "://" not in l}
    have = set(out.values())
    assert links and not [l for l in links if l not in have and not any(f.startswith(l.rstrip("/") + "/") for f in have)]
    assert "install.sh" in have and not any(f.startswith("packaging/public_") for f in have)


def _published():
    """the files of the public tree: what the list keeps here, every file in the exported tree itself"""
    files = [f for f in subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n") if f]
    if not files:
        pytest.skip("a copy of the tree without its git repository")
    return set(PE.select(files, PE.parse_list(open(LIST).read())).values()) if os.path.exists(LIST) else set(files)


def _has(path, have):
    return path in have or any(f.startswith(path.rstrip("/") + "/") for f in have)


def _anchors(text):
    """GitHub's anchors of a markdown page: its headings (code blocks aside) and the ids written in html"""
    heads = re.findall(r"^#{1,6} +(.+?) *$", re.sub(r"^```.*?^```", "", text, flags=re.M | re.S), re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads} | set(re.findall(r'(?:id|name)="([^"]+)"', text))


def _dead_links(page, text, have, read):
    dead = []
    text = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
    for link in [a or b for a, b in re.findall(r"\]\(([^)\s]+)[^)]*\)|(?:src|srcset|href)=\"([^\"\s]+)", text)]:
        if re.match(r"[a-z][a-z+.-]*:|//", link):
            continue
        path, _, anchor = link.partition("#")
        path = os.path.normpath(os.path.join(os.path.dirname(page), path)) if path else page
        if not _has(path, have) or (anchor and path.endswith(".md") and anchor not in _anchors(text if path == page else read(path))):
            dead.append((page, link))
    return dead


def _read(path):
    with open(os.path.join(ROOT, path), encoding="utf-8") as f:
        return f.read()


def test_every_relative_link_of_the_published_pages_has_its_target():
    have = _published()
    pages = sorted(f for f in have if f.endswith(".md"))
    assert {"ARCHITECTURE.md", "README.md", "docs/RELEASE_NOTES_V2.md"} <= set(pages)
    assert not [d for p in pages for d in _dead_links(p, _read(p), have, _read)]


def test_the_published_tree_has_the_community_files_and_one_workflow():
    have = _published()
    assert {"CHANGELOG.md", "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", ".github/ISSUE_TEMPLATE/bug_report.yml"} <= have
    assert [f for f in have if f.startswith(".github/workflows/")] == [".github/workflows/packaging.yml"]


def test_a_dead_link_is_found():
    pages = {"a.md": "# One two\n[x](docs/b.md#three) [y](#one-two) [z](https://e.org/q) <img src=\"p.png\">\n```\n[no](gone.md)\n```\n", "docs/b.md": "## Three\n[up](../a.md#nope) [d](../docs)\n"}
    dead = [d for p, t in pages.items() for d in _dead_links(p, t, set(pages), pages.get)]
    assert dead == [("a.md", "p.png"), ("docs/b.md", "../a.md#nope")]


def test_every_path_named_in_the_architecture_page_is_published():
    have, text = _published(), _read("ARCHITECTURE.md")
    named = set(re.findall(r"(?:kyojin_core|tests|tools|docs|benchmarks)/[\w./-]*[\w/]", text))
    assert len(named) > 30 and not [n for n in named if not _has(n, have)]
    names = {os.path.basename(f) for f in have}
    assert not [n for n in re.findall(r"`(?:[\w./]+/)?([\w.]+\.(?:py|json|h|cu|cpp|sh))`", text) if n not in names]


def test_guard_pattern_catches_what_it_should():
    for bad in ("/" + "Users/someone/x", "/" + "home/someone/models", "~/" + PE.WORKDIR + "/a", "$HOME/" + PE.WORKDIR, "owner: Opus " + "#3",
                "~/scr" + "atch/x", "$HOME/l" + "ab/tree", "~/km" + "lx-mac", "(lead" + "_strix)", "lead" + "_rtxpf's",
                "rule (N" + "eon 12-11)", "Yan" + "iss 12-10", "FAB" + "LE 12-19", "bar (ch" + "ief 23/11)", "(miss" + "ion M26)", "DRAFT, not pub" + "lished"):
        assert PE.GUARD.search(bad), bad
    for ok in ("~/models/x", "/home/", "os.path.expanduser('~')", "Claude Opus 4 is a model", "/usr/local/cuda", "~/scratchpad",
               "a ~/labels dir", "mislead_rtx"):
        assert not PE.GUARD.search(ok), ok


def _repo(tmp_path, files):
    src = tmp_path / "src"
    src.mkdir()
    for rel, text in files.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "commit.gpgsign=false", "commit", "-q", "-m", "one"], ["-c", "commit.gpgsign=false",
                "commit", "-q", "--allow-empty", "-m", "two: private history"]):
        subprocess.run(["git", *cmd], cwd=src, check=True, env=env, capture_output=True)
    check = tmp_path / "check.sh"
    check.write_text('#!/bin/bash\nif grep -n SECRETHOST "$@"; then echo "PUBLIC CHECK FAILED"; exit 1; fi; echo ok\n')
    lst = tmp_path / "list.txt"
    lst.write_text("pkg\ndocs/R.md -> README.md\n")
    return src, check, lst


def _run(src, check, lst, out, *extra):
    return PE.main([str(out), "--repo", str(src), "--list", str(lst), "--check", str(check), "--author", "Pub <pub@example.org>", *extra])


def test_export_builds_one_commit_without_remote_and_checks_clean(tmp_path, capsys):
    src, check, lst = _repo(tmp_path, {"pkg/a.py": "x = 1\n", "docs/R.md": "# Readme\n", "docs/internal.md": "SECRETHOST\n",
                                       "notes.txt": "/" + "home/someone/x\n"})
    out = tmp_path / "out"
    assert _run(src, check, lst, out) == 0
    got = subprocess.run(["git", "ls-files"], cwd=out, capture_output=True, text=True).stdout.split()
    assert sorted(got) == ["README.md", "pkg/a.py"]                    # the private files never reach the tree
    assert subprocess.run(["git", "rev-list", "--count", "HEAD"], cwd=out, capture_output=True, text=True).stdout.strip() == "1"
    assert subprocess.run(["git", "remote"], cwd=out, capture_output=True, text=True).stdout.strip() == ""
    log = subprocess.run(["git", "log", "--format=%an <%ae>|%s"], cwd=out, capture_output=True, text=True).stdout.strip()
    assert log == "Pub <pub@example.org>|Kyojin V2" and "RESULT: CLEAN" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not empty"):
        _run(src, check, lst, out)                                     # never overwrites


@pytest.mark.parametrize("bad,what", [("SECRETHOST\n", "public check: 1 hit"), ("p = '/" + "home/someone/m'\n", "code guard: 1 hit")])
def test_export_fails_on_a_public_check_or_guard_hit(tmp_path, capsys, bad, what):
    src, check, lst = _repo(tmp_path, {"pkg/a.py": bad, "docs/R.md": "# Readme\n"})
    assert _run(src, check, lst, tmp_path / "out") == 1
    o = capsys.readouterr().out
    assert what in o and "pkg/a.py:1" in o and "RESULT: NOT CLEAN" in o


@pytest.mark.parametrize("line", ["CREDITS.md", "assets", "docs/GONE.md -> G.md"])
def test_export_stops_on_a_listed_path_that_matches_nothing(tmp_path, line):
    src, check, lst = _repo(tmp_path, {"pkg/a.py": "x = 1\n", "docs/R.md": "# R\n"})
    lst.write_text(lst.read_text() + "!pkg/never_there.py\n" + line + "\n")     # a drop that matches nothing is fine
    with pytest.raises(SystemExit, match=re.escape(line.split(" ")[0])):
        _run(src, check, lst, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_export_without_public_check_is_never_clean(tmp_path, capsys):
    src, check, lst = _repo(tmp_path, {"pkg/a.py": "x = 1\n", "docs/R.md": "# R\n"})
    with pytest.raises(SystemExit, match="--check"):
        PE.main([str(tmp_path / "o1"), "--repo", str(src), "--list", str(lst), "--author", "P <p@e>"])
    assert PE.main([str(tmp_path / "o2"), "--repo", str(src), "--list", str(lst), "--author", "P <p@e>", "--no-public-check"]) == 1
    assert "NOT RUN" in capsys.readouterr().out
