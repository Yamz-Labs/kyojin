import argparse
import os

import pytest
pytest.importorskip("torch")
import torch

from kyojin_core.kv import kvwin as K
from kyojin_core.server import v1_flags as V


def ring_rows(pos: torch.Tensor, cfg: K.KVWinCfg) -> torch.Tensor:
    """ring row of absolute position(s) pos"""
    return torch.where(pos < cfg.S, pos, cfg.S + (pos - cfg.S) % cfg.Rc)


def ring_positions(end: int, cfg: K.KVWinCfg) -> torch.Tensor:
    """position held by every ring row once positions < end were written; -1 = row never written"""
    r = torch.arange(cfg.R)
    last = end - 1
    p = torch.where(r < cfg.S, r, last - (last - cfg.S - (r - cfg.S)) % cfg.Rc)
    return torch.where((r < cfg.S) & (r > last) | (r >= cfg.S) & (p < cfg.S), torch.full_like(p, -1), p)


def ov_write_ref(ov_k, ov_v, slot: int, k: torch.Tensor, v: torch.Tensor, start: int, cfg: K.KVWinCfg):
    """reference writer, one sequence: k, v [q_len, kvh, hd] are positions start..start+q_len-1"""
    for t in range(k.shape[0]):
        p = start + t
        row = p if p < cfg.S else cfg.S + (p - cfg.S) % cfg.Rc
        ov_k[slot, row] = k[t]
        ov_v[slot, row] = v[t]


def ring_attend_ref(q, ov_k, ov_v, slot: int, start: int, cfg: K.KVWinCfg, scale: float):
    """reference fp16 ring partial for one sequence: q [T, n_q, hd] at positions start..start+T-1 (rows already written).
    -> (m [T, n_q], l [T, n_q], acc [T, n_q, hd]) over the sinks and the window [pos-W+1, pos] of every query row, fp32 (unnormalised)"""
    T, nq, hd = q.shape
    kvh = ov_k.shape[2]
    g = nq // kvh
    held = ring_positions(start + T, cfg).to(q.device)
    out_m = torch.full((T, nq), float("-inf"), device=q.device)
    out_l = torch.zeros(T, nq, device=q.device)
    out_a = torch.zeros(T, nq, hd, device=q.device)
    for t in range(T):
        qa = start + t
        ok = (held >= 0) & (held <= qa) & ((held < cfg.S) | (held > qa - cfg.W))
        for h in range(nq):
            kv = h // g
            s = (ov_k[slot, :, kv].float() @ q[t, h].float()) * scale
            s = torch.where(ok, s, torch.full_like(s, float("-inf")))
            m = s.max()
            if torch.isinf(m):
                continue
            e = torch.exp(s - m)
            out_m[t, h], out_l[t, h] = m, e.sum()
            out_a[t, h] = e @ ov_v[slot, :, kv].float()
    return out_m, out_l, out_a


def test_parse_spec():
    assert K.parse_spec("4:128") == K.KVWinCfg(4, 128, 128 + K.MAX_DRAFT, 4 + 128 + K.MAX_DRAFT)
    assert K.parse_spec(None) is None and K.parse_spec("off") is None and K.parse_spec("0") is None
    for bad in ("4", "a:b", "4:0", "-1:8", "1000:5000"):
        with pytest.raises(ValueError):
            K.parse_spec(bad)


def test_ring_rows_and_positions_agree():
    cfg = K.parse_spec("3:8")
    for end in (1, 2, 3, 5, 11, 12, 40):
        pos = ring_positions(end, cfg)
        for p in range(end):
            r = int(ring_rows(torch.tensor(p), cfg))
            held = int(pos[r])
            assert held >= 0
            if p < cfg.S or p > end - 1 - cfg.Rc:            # a sink, or one of the last Rc positions: still in the ring
                assert held == p


def test_ring_partial_plus_pool_equals_exact_attention():
    """sinks + window from the fp16 ring, the middle from the 'pool' (here exact too): the merged softmax equals plain causal attention"""
    torch.manual_seed(0)
    cfg = K.parse_spec("2:6")
    n, nq, kvh, hd = 20, 4, 2, 8
    k, v = torch.randn(n, kvh, hd), torch.randn(n, kvh, hd)
    ov_k, ov_v = torch.zeros(1, cfg.R, kvh, hd), torch.zeros(1, cfg.R, kvh, hd)
    ov_write_ref(ov_k, ov_v, 0, k[:15], v[:15], 0, cfg)
    ov_write_ref(ov_k, ov_v, 0, k[15:], v[15:], 15, cfg)
    start, T, scale = 15, 5, 0.3
    q = torch.randn(T, nq, hd)
    m_r, l_r, a_r = ring_attend_ref(q, ov_k, ov_v, 0, start, cfg, scale)
    g = nq // kvh
    for t in range(T):
        qa = start + t
        for h in range(nq):
            kv = h // g
            s = (k[:qa + 1, kv] @ q[t, h]) * scale
            ref = torch.softmax(s, 0) @ v[:qa + 1, kv]
            pool = torch.arange(qa + 1)
            inpool = (pool >= cfg.S) & (pool <= qa - cfg.W)                  # the pool serves [S, q-W]
            sp = torch.where(inpool, s, torch.full_like(s, float("-inf")))
            mp = sp.max() if inpool.any() else torch.tensor(float("-inf"))
            ep = torch.exp(sp - mp) if inpool.any() else torch.zeros_like(sp)
            m = torch.maximum(mp, m_r[t, h])
            den = ep.sum() * torch.exp(mp - m) + l_r[t, h] * torch.exp(m_r[t, h] - m) if inpool.any() else l_r[t, h]
            num = (ep @ v[:qa + 1, kv]) * torch.exp(mp - m) + a_r[t, h] * torch.exp(m_r[t, h] - m) if inpool.any() else a_r[t, h]
            torch.testing.assert_close(num / den, ref, atol=1e-5, rtol=1e-5)


def test_rewind_cold_protocol():
    st = {"_kvwin": K.RingState(K.parse_spec("2:6"), 1, 4, "cpu")}
    K.note_rewind(st, 40, 38)                                                # <= MAX_DRAFT: free
    assert K.ctx_for(st, 38) is not None
    K.note_rewind(st, 100, 10)                                               # longer: the pool alone for the next Rc rows
    assert K.ctx_for(st, 10) is None and K.ctx_for(st, 10 + st["_kvwin"].cfg.Rc - 1) is None
    assert K.ctx_for(st, 10 + st["_kvwin"].cfg.Rc) is not None


def test_attach_only_when_switched_on(monkeypatch):
    monkeypatch.delenv("KYOJIN_KVWIN", raising=False)
    st = {}
    K.attach(st, 2, 8, "cpu")
    assert "_kvwin" not in st
    monkeypatch.setenv("KYOJIN_KVWIN", "4:16")
    K.attach(st, 2, 8, "cpu")
    assert st["_kvwin"].ov_k.shape == (1, 4 + 16 + K.MAX_DRAFT, 2, 8)


def _apply(spec, device):
    ap = argparse.ArgumentParser()
    V.add_args(ap)
    ap.add_argument("--device", default=device)
    a = ap.parse_args(["--kvwin", spec])
    env = {}
    return V.apply(a, env), env


def test_flag_maps_to_env_on_torch_and_refuses_mlx_and_garbage():
    notes, env = _apply("4:128", "cuda")
    assert env["KYOJIN_KVWIN"] == "4:128" and "KYOJIN_KVWIN=4:128" in notes[0]
    with pytest.raises(SystemExit, match="not supported in V2 on MLX"):
        _apply("4:128", "mlx")
    with pytest.raises(SystemExit, match="sink:window"):
        _apply("4:4:32:4:64", "cuda")
