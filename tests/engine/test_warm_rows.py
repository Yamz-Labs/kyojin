# SPDX-License-Identifier: MIT
"""Table rows on disk: what a prompt pass asks for ahead of its layers, how often it reads them, and the rows of a waiting prompt (CPU, a small table file)."""
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kyojin_core.engine import host_rows as HR
from kyojin_core.engine.ngram_hash import engram_compute_ids
from kyojin_core.ext.mlx.engram_rows import EngramSpec, RowMap
from kyojin_core.graph.engram_block import QkEngramState
from kyojin_core.weights import rowtable as RT
from kyojin_core.weights.gguf_common import _RowTableBase


def _table(tmp_path, rows, width=64):
    data = np.random.default_rng(0).integers(0, 256, (rows, width), dtype=np.uint8)
    f = tmp_path / "t.bin"
    f.write_bytes(data.tobytes())
    tb = RT.SsdRowTable({"weight": [RT.Segment(0, rows, str(f), 0, width)]})
    tb.nocache = True                                       # the row cache of the servers that keep the table out of the page cache
    tb._get_row_cache("weight")
    tb.warm_rows = lambda: 1 << 20                          # the cache holds this whole table: no share of it is refused
    return tb, data


SPEC = EngramSpec((1, 5), (900, 900), 4, 101, 2, 8, 0, 97)


class State(QkEngramState):
    def rows_module(self):
        return NS(EngramSpec=EngramSpec, RowMap=RowMap)


CFG = {"engram": dict(layer_ids=SPEC.layer_ids, num_embeddings=SPEC.num_embeddings, max_ngram_size=SPEC.max_ngram_size, vocab_size=SPEC.vocab_size,
                      n_heads=SPEC.n_heads, head_dim=SPEC.head_dim, pad_token_id=SPEC.pad_token_id, compressed_vocab_size=SPEC.compressed_vocab_size)}


def _qk(tmp_path):
    token_map = np.arange(200) % 97
    n_rows = int(max(RowMap(SPEC, token_map).offsets.max(1)) + 400)
    tb, data = _table(tmp_path, n_rows)
    node = NS(block="engram_qk", state="e", weights={"table": "t"}, params={"layer": 5})
    ex = NS(g=NS(nodes=[node]), w=lambda name: NS(rows=tb, token_map=token_map), state={"e": State(CFG)})
    return ex, tb, data, token_map


def _drained(tb):
    """every background read asked for so far is done"""
    while HR._WARM.busy:
        tb._pre_pool.submit(int).result()


def test_the_rows_at_any_position_are_those_the_forwards_ask_for(tmp_path):
    ex, _, _, tm = _qk(tmp_path)
    ids, st = np.random.default_rng(1).integers(0, 200, 90).tolist(), ex.state["e"]
    whole, rows = RowMap(SPEC, tm)(ids)[:, 1], st.reader(ids, tm, 5)
    for a, b in ((0, 90), (1, 9), (3, 4), (40, 90)):
        np.testing.assert_array_equal(rows(a, b), whole[a:b])
    assert st.rowmap is None                                 # another thread asks: the sequence is not touched


@pytest.mark.parametrize("start,at,first", [(0, 0, 0), (100, 100, 100), (0, 1100, 1024)])
def test_a_waiting_prompt_finds_its_rows_in_memory(tmp_path, start, at, first):
    """pieces behind the row the prompt stands at are left out"""
    ex, tb, data, tm = _qk(tmp_path)
    ids = np.random.default_rng(2).integers(0, 200, 1500).tolist()
    HR.host_rows(ex).warm(ids, start, lambda: at)
    _drained(tb)
    rows = RowMap(SPEC, tm)(ids)[first:, 1]
    miss = RT.STATS["cache_misses"]
    np.testing.assert_array_equal(tb.read(rows)["weight"], data[rows.reshape(-1)])
    assert RT.STATS["cache_misses"] == miss


def test_a_prompt_that_left_reads_nothing_and_a_small_cache_is_not_overrun(tmp_path):
    ex, tb, _, _ = _qk(tmp_path)
    ids, miss = np.random.default_rng(3).integers(0, 200, 1500).tolist(), RT.STATS["cache_misses"]
    HR.host_rows(ex).warm(ids, 0, lambda: None)
    _drained(tb)
    tb.warm_rows = lambda: 6 * 700                           # room for one piece of 512 rows x 6 ids
    seen = []
    tb.warm = lambda r, rest: seen.append(r.shape[0]) or tb._pre_pool.submit(int)
    HR.host_rows(ex).warm(ids, 0, lambda: 0)
    HR.host_rows(ex).warm(ids, 0, lambda: 0, share=2)        # half the room: not one whole piece
    _drained(tb)
    assert RT.STATS["cache_misses"] == miss and seen == [512]


def test_prompts_are_read_ahead_one_after_the_other_and_a_failed_read_stops_nothing(tmp_path):
    ex, tb, _, _ = _qk(tmp_path)
    seen = []

    def warm(r, rest):
        seen.append(r.shape[0])
        return tb._pre_pool.submit((lambda: 1 / 0) if len(seen) == 1 else int)
    tb.warm = warm
    gate = tb._pre_pool.submit(time.sleep, 0.05)
    for n in (1100, 600):
        HR.host_rows(ex).warm(list(range(100)) * (n // 100), 0, lambda: 0)
    gate.result()
    _drained(tb)
    assert seen == [512, 512, 76, 512, 88]


def test_the_hashed_engram_block_reads_the_same_rows(tmp_path):
    ssd, _ = _table(tmp_path, 1000)
    tb = _RowTableBase.__new__(_RowTableBase)                # the table of a GGUF pack: a reader around the same file table
    tb._ssd = ssd
    hp = dict(ngram=3, heads=2, mult=[3, 5, 7], primes=[101, 103, 107, 109], offs=[0, 101, 204, 311], token_map=np.arange(50), pad_id=0)
    node = NS(block="engram", state="e", weights={"table": "t"}, params=hp)
    ex = NS(g=NS(nodes=[node]), w=lambda name: tb, state={"e": {}})
    ids = np.random.default_rng(4).integers(0, 50, 60).tolist()
    whole = engram_compute_ids(ids, {}, **hp)[0]
    _, rows = HR.host_rows(ex)._reader("engram", node, ids)
    for a, b in ((0, 60), (1, 7), (30, 60)):
        np.testing.assert_array_equal(rows(a, b), whole[a:b])
    HR.host_rows(ex).warm(ids, 0, lambda: 0)
    _drained(ssd)
    miss = RT.STATS["cache_misses"]
    ssd._read_uniq_cached(np.unique(whole), "weight")
    assert RT.STATS["cache_misses"] == miss


def test_a_ragged_pass_reads_every_row_of_its_lanes_once(tmp_path):
    """the block runs lane by lane there: a request of all lanes' ids together matched none of them, and each lane read its rows again"""
    ex, tb, data, tm = _qk(tmp_path)
    lanes = [NS(g=ex.g, w=ex.w, state={"e": State(CFG)}) for _ in range(3)]
    parts = [np.random.default_rng(5 + i).integers(0, 200, n).tolist() for i, n in enumerate((700, 40, 1))]
    seen, read = [], tb._read_uniq
    tb._read_uniq = lambda u: seen.append(len(u)) or read(u)
    HR.read_ahead_lanes(lanes, parts, joined=False)
    tb._pre_pool.submit(int).result()
    for ln, p in zip(lanes, parts):
        rows = RowMap(SPEC, tm)(p)[:, 1]
        np.testing.assert_array_equal(tb.read(rows)["weight"], data[rows.reshape(-1)])
    assert len(seen) == len(lanes)
