"""The captured rounds (engine/graph_decode_ops) bound to the torch op table: whole-step graph for decode (T == 1), a speculative verify of a
fixed row count, N sessions, the slot arena, a mixed step, or any callable over static tensors (capture-safe blocks, static KV: static_kv_ok).
    gd = GraphDecode(executor); logits = gd.step(token_id_int_or_tensor, position)       # static output tensor, valid until the next step
    gv = GraphDecode(executor, rows=5, wrap=verify_pass); o = gv.run([t0, .., t4], p0)   # all outputs of one 5-row pass at p0 .. p0 + 4
Steps 1-2 run eager (lazy inits, autotune), step 3 captures (a capture records, it does not execute) and replays; later steps = copy-in + replay.
Positions live in a device tensor, so one capture serves every position. A KV capacity change (kv/live.py) recaptures; reserve(ex, n) sizes it
once up front. State ints ("n") are fixed up after every replay (n = p0 + rows: a spec driver then rewinds them to the kept length)."""
from kyojin_core.backends.torch_graph_decode_ops import TorchDecodeOps, reserve_positions as ensure_positions  # noqa: F401
from kyojin_core.engine.graph_decode_ops import (  # noqa: F401 - the neutral names servers / spec / tests reach through this module
    CAPTURE_FALLBACKS, CAPTURE_WARMUPS, QSA_WINDOW_BLOCKS, Round as _Round, argmax_pick, capture_fallbacks,
    capture_warmups, fix_state_n as _fix_state_n, in_mix_graph, set_index_window, state_caps as _state_caps, window_free)

_RowStage, _grow_state, reserve = TorchDecodeOps.row_stage, TorchDecodeOps.grow_state, TorchDecodeOps.reserve


class Round(_Round):
    o = TorchDecodeOps


GraphDecode = Round.solo                  # gd.step(token, position) -> static logits; GraphDecode(ex, rows=M, wrap=verify_pass).run(toks, p0) = a verify block
BatchGraphDecode = Round.batch            # BatchGraphDecode([ex1, ...], rows=M).run(toks, poss) -> [N * M, vocab] static
ArenaGraphDecode = Round.slot_arena       # ag.rows_meta = (execs, slots, deltas); ag.run(toks, poss)
MixGraphDecode = Round.mix                # MixGraphDecode(execs, seg_lens).run(flat_tokens, flat_positions, reserve)
GraphFn = Round.call                      # a callable over static device tensors as one graph
