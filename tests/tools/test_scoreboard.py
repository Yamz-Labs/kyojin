import importlib.util
import os

_P = os.path.join(os.path.dirname(__file__), "..", "..", "tools", "scoreboard.py")
_S = importlib.util.spec_from_file_location("scoreboard", _P)
sb = importlib.util.module_from_spec(_S)
_S.loader.exec_module(sb)

DATA = {
    "machines": {"boxa": {"label": "s", "bw_gbs": 200, "bw_src": "x"}},
    "models": {"a": "A"},
    "cells": [
        {"m": "boxa", "mod": "a", "col": "pf8K", "v": [90, 94], "sha": "nosuchsha", "src": "s", "v1": 100, "v1src": "v"},
        {"m": "boxa", "mod": "a", "col": "dec1u", "v": 20.0, "sha": "nosuchsha", "src": "s", "plain": True},
        {"m": "boxa", "mod": "a", "col": "pf32K", "v": 50, "sha": "nosuchsha", "src": "s", "v1": 80, "v1src": "v", "cmp": False},
    ],
    "competitors": [{"m": "boxa", "mod": "a", "col": "dec1u", "v": 40.0, "eng": "e", "src": "u"}],
    "roofline": [{"m": "boxa", "mod": "a", "col": "dec1u", "bytes_gb": 5.0, "src": "t"}],
    "owners": {"boxa:pf": "W-X", "default": "nobody"},
}


def test_status_owner_roofline_and_missing():
    rows = {r["col"]: r for r in sb.build(DATA, "HEAD", ".")}
    pf = rows["pf8K"]
    assert abs(pf["ratio"] - 0.92) < 1e-9 and pf["status"] == "RED" and pf["owner"] == "W-X"
    d = rows["dec1u"]
    assert d["status"] == "NO_V1/RED-COMP" and d["owner"] == "nobody" and d["roof"].startswith("50%")
    assert rows["pf32K"]["status"] == "NOT-COMPARABLE" and rows["pf32K"]["ratio"] is None
    assert sb.grid_cell(None) == "not measured"
    assert rows["pf8K"]["behind"] is None


def test_stale_is_measurement_age_not_commits_behind():
    """STALE = measured more than STALE_AFTER_H hours ago (cell `t`, else the commit time of its SHA); sha + commits behind stay info."""
    base = {"machines": {"boxa": {"label": "s", "bw_gbs": 200, "bw_src": "x"}}, "models": {"a": "A"}, "owners": {"default": "n"}}
    now = 1_800_000_000.0
    h = 3600.0
    data = {**base, "cells": [
        {"m": "boxa", "mod": "a", "col": "pf8K", "v": 90, "sha": "nosuchsha", "src": "s", "v1": 100,
         "t": sb.dt.datetime.fromtimestamp(now - 2 * h).isoformat(timespec="seconds")},
        {"m": "boxa", "mod": "a", "col": "dec1u", "v": 20, "sha": "nosuchsha", "src": "s",
         "t": now - 13 * h},
        {"m": "boxa", "mod": "a", "col": "pf32K", "v": 50, "sha": "nosuchsha", "src": "s"},
    ]}
    rows = {r["col"]: r for r in sb.build(data, "HEAD", ".", now=now)}
    assert rows["pf8K"]["stale"] is False and abs(rows["pf8K"]["age_h"] - 2.0) < 1e-6
    assert rows["dec1u"]["stale"] is True and abs(rows["dec1u"]["age_h"] - 13.0) < 1e-6
    assert rows["pf32K"]["stale"] is True and rows["pf32K"]["age_h"] is None        # no t, unknown sha -> stale
    assert rows["pf8K"]["behind"] is None                                           # commits behind is info only
    assert sb.STALE_AFTER_H == 12.0 and sb.ts_of("2026-12-18T20:00:00") is not None and sb.ts_of("junk") is None
    # default parameter: a cell without t falls back to its SHA's commit time (here the repo HEAD)
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    sh = sb.git("rev-parse", "--short=9", "HEAD", cwd=root)
    ct = sb.commit_time(sh, root)
    d2 = {**base, "cells": [{"m": "boxa", "mod": "a", "col": "pf8K", "v": 90, "sha": sh, "src": "s", "v1": 100}]}
    r_fresh = sb.build(d2, "HEAD", root, now=ct + 3600)[0]
    r_old = sb.build(d2, "HEAD", root, now=ct + 13 * h)[0]
    assert r_fresh["stale"] is False and r_old["stale"] is True
    assert (sb.build(d2, "HEAD", root, now=ct + 13 * h, stale_after_h=24.0)[0]["stale"]) is False   # one parameter


def test_invalid_cell_is_marked_invalid_not_red_or_not_measured():
    """a cell whose raw run had cached_tokens > 0 in a cold pf band is INVALID: never a number, never RED."""
    data = {**DATA, "cells": DATA["cells"] + [
        {"m": "boxa", "mod": "a", "col": "pf128K", "v": 838.8, "sha": "nosuchsha", "src": "s", "v1": 120, "v1src": "v",
         "invalid": True, "note": "INVALID: band 128K cached_tokens=32621"}]}
    rows = {r["col"]: r for r in sb.build(data, "HEAD", ".")}
    inv = rows["pf128K"]
    assert inv["status"] == "INVALID" and inv["ratio"] is None and inv["owner"] == "-"
    assert sb.grid_cell(inv) == "INVALID"
