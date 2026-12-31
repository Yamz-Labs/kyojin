"""A lane that resumes from a cached prefix keeps its drafter (the lane snapshots / restores / rebuilds the drafter state at a prefix hit: reuse when
the drafter can continue from the hit, cold head resume on the suffix when a head cannot, full-prompt token reset when it has no head KV), never
a plain decode because of the cache hit. CPU toys, one per drafter kind: MTP head (head-only session GraphSpec), block drafter, n-gram copy.
Greedy tokens == plain tokens, the drafter drafts on the resumed request (draft_n > 0, policy head_drafted > 0)."""
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from kyojin_core.backends.torch_ref import TorchRef, new_state  # noqa: E402
from kyojin_core.graph.builders import build  # noqa: E402
from kyojin_core.graph.sessions import SessionPool  # noqa: E402
from kyojin_core.server.batch_engine import BatchGraphEngine  # noqa: E402
from kyojin_core.spec.heads.mtp_gqa import PackMTPDrafter, with_taps
from kyojin_core.spec.heads.mtp_head import PackMTPHead# noqa: E402
from tests.server.test_kv_disk_spec import HCFG  # noqa: E402

V, D, F = 64, 32, 48
# pure attention trunk (plain append KV: rewinds in place to any cached length), 2 layers, same dims as QCFG
A3 = dict(model_type="qwen3_moe", num_hidden_layers=2, hidden_size=D, rms_norm_eps=1e-6, num_attention_heads=4, num_key_value_heads=2,
          head_dim=8, rope_theta=1e4, num_experts=0, vocab_size=V, mlp_only_layers=[0, 1])
AH = dict(A3, attn_output_gate=False)                                     # A3 with the MTP head's gate-free q (the pack's own head config)
# 4-layer trunk for the block drafter (taps l1.out / l3.out, hidden 64, vocab 300 = tests/spec/block_pack.py)
B4 = dict(A3, num_hidden_layers=4, hidden_size=64, head_dim=16, vocab_size=300, mlp_only_layers=[0, 1, 2, 3])


def _wall(cfg):
    g = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, generator=g) * 0.3                       # noqa: E731
    Dh, n = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"])
    nhd, nkv = int(cfg["head_dim"]), int(cfg["num_key_value_heads"])
    q, kv, ff = int(cfg["num_attention_heads"]) * nhd, nkv * nhd, 2 * int(cfg["hidden_size"])
    shapes = {"embed.weight": (int(cfg["vocab_size"]), Dh), "head.weight": (int(cfg["vocab_size"]), Dh), "final_norm.weight": (Dh,)}
    for i in range(n):
        L = f"layers.{i}"
        shapes.update({f"{L}.attn_norm.weight": (Dh,), f"{L}.ffn_norm.weight": (Dh,), f"{L}.attn.q.weight": (q, Dh), f"{L}.attn.k.weight": (kv, Dh),
                       f"{L}.attn.v.weight": (kv, Dh), f"{L}.attn.o.weight": (Dh, q), f"{L}.mlp.gate.weight": (ff, Dh), f"{L}.mlp.up.weight": (ff, Dh),
                       f"{L}.mlp.down.weight": (Dh, ff)})
    if cfg is A3 or cfg is AH:                                             # the MTP head tables (tests/server/test_kv_disk_spec._weights)
        P, NH, NKV, HD = "mtp.layers.0.", 4, 2, 8
        shapes.update({"mtp.fc.weight": (Dh, 2 * Dh), "mtp.pre_fc_norm_embed.weight": (Dh,), "mtp.pre_fc_norm_hidden.weight": (Dh,),
                       "mtp.norm.weight": (Dh,), P + "attn_norm.weight": (Dh,), P + "ffn_norm.weight": (Dh,), P + "attn.q.weight": (NH * HD, Dh),
                       P + "attn.k.weight": (NKV * HD, Dh), P + "attn.v.weight": (NKV * HD, Dh), P + "attn.o.weight": (Dh, NH * HD),
                       P + "attn.q_norm.weight": (HD,), P + "attn.k_norm.weight": (HD,), P + "mlp.gate.weight": (2 * Dh, Dh),
                       P + "mlp.up.weight": (2 * Dh, Dh), P + "mlp.down.weight": (Dh, 2 * Dh)})
    cache = {k: (torch.ones(*s) + r(*s) * 0.1 if k.endswith("norm.weight") else r(*s)) for k, s in shapes.items()}
    if cfg is _NG:                                                         # every logit ties: greedy = token 0 (the copy drafter repeats a run of 0s)
        cache["head.weight"] = torch.zeros(int(cfg["vocab_size"]), Dh)
    return lambda name: cache[name] if name in cache else None


_NG = dict(A3)                                                            # the same dims, zeroed head (a plain-decoded reference matches it)


def _engine(cfg, spec_head=None, taps=()):
    W = _wall(cfg)
    g = build(cfg, None)
    if taps:
        g = with_taps(g, tuple(taps))
    pool = SessionPool(g, TorchRef(), W, new_state, max_ctx=512, max_sessions=3, chunk=16)
    if spec_head is not None:
        pool.spec_head = spec_head(W)
    return BatchGraphEngine(pool, slots=1, ctx=512, log=lambda *a: None)


def _ask(eng, ids, n=24):
    h = eng.submit(ids, max_new=n)
    toks = []
    while True:
        ev = h.events.get(timeout=120)
        if ev[0] != "tok":
            break
        toks.append(ev[1])
    assert ev[1] == "length", ev
    return toks, ev[2]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("KYOJIN_KV_DISK_OFF", "KYOJIN_PC_KEEP", "KYOJIN_PC_MIN", "KYOJIN_SPEC"):
        monkeypatch.delenv(k, raising=False)


IDS = torch.randint(1, V - 1, (300,), generator=torch.Generator().manual_seed(21)).tolist()


def _plain(cfg, ids, n=24):
    os.environ["KYOJIN_SPEC"] = "0"
    eng = _engine(cfg)
    eng.start()
    try:
        return _ask(eng, ids, n)[0]
    finally:
        eng.stop()
        os.environ.pop("KYOJIN_SPEC", None)


def _mtp_head(W):
    return (lambda: PackMTPDrafter(PackMTPHead(TorchRef(), W, HCFG), depth=3, graph=False), ["hn"])


def test_lane_prefix_hit_keeps_the_mtp_head_cold_resumed_on_the_suffix():
    """a kept conversation sharing only a prefix shorter than its prompt end (a system lead, a longer earlier prompt): the head cannot rewind to
    the hit exactly -> cold head resume on the suffix (GraphSpec._cold_resume), the lane still drafts, tokens == plain"""
    eng = _engine(A3, spec_head=_mtp_head, taps=("hn",))
    ids2 = IDS[:200] + [(t * 3 + 7) % (V - 2) + 1 for t in range(20)]
    plain = _plain(A3, ids2)
    eng.start()
    try:
        _ask(eng, IDS)
        d0 = eng.stats.get("batch_spec_no_drafter", 0)
        toks, info = _ask(eng, ids2)
        gs = eng.pool.sess[eng.sid]["gspec"]
        assert info["cached_tokens"] == 200, info                           # the trunk kept its hit
        assert gs.cold_n == 1 and gs._hb == 200, (gs.cold_n, gs._hb)        # the head restarted on the suffix, in its own frame
        assert gs.dr.ids[:len(ids2) - 200] == ids2[200:]                # head frame: row 0 = prompt row 200
        assert eng.stats.get("batch_spec_no_drafter", 0) == d0, info
        assert info.get("draft_n", 0) > 0 and (eng.spec_policy_last or {}).get("head_drafted", 0) > 0, info
    finally:
        eng.stop()
    assert toks == plain


def test_lane_prefill_feeds_the_sessions_own_head_without_a_pool_head():
    """no pool head (--slots 1 / pack-bound profile: pool.spec_head None): the session's GraphSpec drafts with the pack's own MTP head. The
    lane's prefill must feed that head (the pool run returns the session's tap rows, ex.taps -> on_chunk), so the next prefix hit reuses it in
    place; before, the pool run returned no taps without a pool head and the head saw none of the prompt rows (every hit cold-resumed)"""
    eng = _engine(AH, spec_head=None)
    ids2 = IDS[:200] + [(t * 3 + 7) % (V - 2) + 1 for t in range(20)]
    plain = _plain(AH, ids2)
    eng.start()
    try:
        _, info1 = _ask(eng, IDS[:200])
        ss = eng.pool.sess[eng.sid]
        gs = ss.get("gspec")
        assert eng.pool.spec_head is None and type(gs).__name__ == "GraphSpec" and type(gs.dr).__name__ == "PackMTPDrafter"
        assert tuple(ss["ex"].taps) == ("hn",), ss["ex"].taps              # the pool run of this session returns its head's tap rows
        assert gs.dr.mv >= 199, gs.dr.mv                                    # the prompt rows reached the head through the lane prefill
        assert info1.get("draft_n", 0) > 0, info1
        toks, info = _ask(eng, ids2)
        assert info["cached_tokens"] == 200, info
        assert gs.cold_n == 0 and gs._hb == 0, (gs.cold_n, gs._hb)          # the head continued from the hit, no cold restart
        assert info.get("draft_n", 0) > 0, info
    finally:
        eng.stop()
    assert toks == plain


def test_lane_prefix_hit_reuses_the_block_drafter(tmp_path):
    from kyojin_core.spec.heads.block_drafter import BlockDraftHead
    from kyojin_core.spec.heads.context_drafter import ContextDrafter
    from tests.spec import block_pack as BP
    tmp = Path(tmp_path) / "dflash"
    tmp.mkdir()
    BP.dflash_pack(tmp, 12)
    W = _wall(B4)
    g = with_taps(build(B4, None), ("l1.out", "l3.out"))
    head = BlockDraftHead("torch", str(tmp), g, TorchRef(), W, cap=512, dev="cpu", log=lambda *a: None)
    eng = _engine(B4, spec_head=lambda W2: (lambda: ContextDrafter(head), list(head.taps)), taps=head.taps)
    ids = torch.randint(1, B4["vocab_size"] - 1, (300,), generator=torch.Generator().manual_seed(21)).tolist()
    ids2 = ids[:200] + [(t * 3 + 7) % (B4["vocab_size"] - 2) + 1 for t in range(20)]
    plain = _plain(B4, ids2)
    eng.start()
    try:
        _ask(eng, ids)
        d0 = eng.stats.get("batch_spec_no_drafter", 0)
        toks, info = _ask(eng, ids2)
        assert info["cached_tokens"] == 200, info
        assert eng.stats.get("batch_spec_no_drafter", 0) == d0, info
        assert info.get("draft_n", 0) > 0 and (eng.spec_policy_last or {}).get("head_drafted", 0) > 0, info
    finally:
        eng.stop()
    assert toks == plain


def test_lane_prefix_hit_keeps_the_ngram_copy_drafter(monkeypatch):
    """a drafter with no head KV (n-gram copy over the tokens): the resumed lane re-reads the prompt's tokens and drafts from the hit"""
    base = torch.randint(1, V - 1, (150,), generator=torch.Generator().manual_seed(3)).tolist()
    ids = base[:40] + [0] * 20 + base[60:148] + [0, 0]                     # a run of token 0 + a 0,0 tail: the greedy token 0 repeats it
    ids2 = ids + [0, 0]
    plain = _plain(_NG, ids2, 30)
    monkeypatch.setenv("KYOJIN_SPEC", "ngram")
    eng = _engine(_NG)
    eng.start()
    try:
        t1, _ = _ask(eng, ids, 30)
        assert t1[:4] == [0, 0, 0, 0]
        d0 = eng.stats.get("batch_spec_no_drafter", 0)
        toks, info = _ask(eng, ids2, 30)
        assert info["cached_tokens"] == 151, info
        assert eng.stats.get("batch_spec_no_drafter", 0) == d0, info
        assert info.get("draft_n", 0) > 0, info
    finally:
        eng.stop()
    assert toks == plain


def test_pool_decode_paths_return_the_session_heads_taps_without_a_pool_head():
    """--slots 1 (pool.spec_head None): the session's GraphSpec head is fed by the pool's own runs. The decode paths a lone lane's plain
    rows take (decode_round, the batched eager decode on captured-graph backends) must return the session head's tap rows too: _taps_from
    was gated on the bound pool head, so every plain row's h was dropped and the head drafted one token behind (GLM 8K acc 0 at --slots 1)"""
    W = _wall(AH)
    pool = SessionPool(build(AH, None), TorchRef(), W, new_state, max_ctx=256, max_sessions=2, chunk=16)
    sid = pool.open()
    pool.prefill(sid, IDS[:40])
    gs = pool.decoder(sid)
    assert pool.spec_head is None and tuple(gs.taps) == ("hn",) and tuple(pool.sess[sid]["ex"].taps) == ("hn",)
    pool._decode_batch_eager([sid], {sid: int(IDS[40])})
    hn = pool._last_taps.get(sid)
    assert hn is not None and tuple(hn.shape) == (1, 32), None if hn is None else hn.shape
    pool.decode_round({sid: int(IDS[41])})
    hn = pool._last_taps.get(sid)
    assert hn is not None and tuple(hn.shape) == (1, 32), None if hn is None else hn.shape
