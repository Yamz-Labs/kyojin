# SPDX-License-Identifier: MIT
"""Plain mx-op oracles of the Metal attention kernels (test code): the same cell lists and maths in fp32."""
import mlx.core as mx


def flash_pf(q, k, v, qpos, kpos, *, scale: float, tab=None, sinks=None, window: int = 0):
    """Same math from mx ops in fp32 (tests): [T, H * hd] float32."""
    T, H, hd = q.shape
    S, KV = k.shape[0], k.shape[1]
    G = H // KV
    qf, kf, vf = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
    kh = mx.repeat(kf, G, axis=1)                                  # [S, H, hd]
    vh = mx.repeat(vf, G, axis=1)
    sc = mx.einsum("thd,shd->ths", qf, kh) * scale
    d = qpos.astype(mx.float32)[:, None] - kpos.astype(mx.float32)[None, :]
    if tab is not None:
        ext = tab.shape[2]
        di = mx.clip(d, 0, ext - 1).astype(mx.int32)
        b = mx.take_along_axis(tab.astype(mx.float32), mx.broadcast_to(di[:, None, :], (T, H, S)), axis=-1)
        sc = sc + mx.where(((d < 0) | (d >= ext))[:, None, :], 0.0, b)
    masked = d < 0
    if window:
        masked = masked | (d >= window)
    sc = mx.where(masked[:, None, :], -mx.inf, sc)
    if sinks is not None:
        sk = sinks.astype(mx.float32)
        sc = mx.concatenate([sc, mx.broadcast_to(sk if sk.ndim == 2 else sk[None], (T, H))[:, :, None]], axis=-1)
    p = mx.softmax(sc, axis=-1)[..., :S]
    return mx.einsum("ths,shd->thd", p, vh).reshape(T, H * hd)


def mla_decode(qa, q_pe, buf, off, kind: int, extra, sinks, scale: float, window: int):
    """The same cell lists and maths in plain mx ops (fp32): the unit-test oracle of the kernel and of the stock chain. -> [1, nh, L, 512] fp32.
    Runs on the CPU stream whatever the default device: the GPU fp32 matmul of this Mac (applegpu_g17d, mlx 0.29) is not a full-fp32 product (the f32 kernel case differed by 6e-4 from it with ONE visible key,
    where the kernel is a plain fp32 dot + exp), so an oracle on the GPU would cap the fp32 contract at the matmul's own error."""
    with mx.stream(mx.cpu):
        return _mla_decode(qa, q_pe, buf, off, kind, extra, sinks, scale, window)


def _mla_decode(qa, q_pe, buf, off, kind: int, extra, sinks, scale: float, window: int):
    KV = qa.shape[-1]
    _, nh, L, _ = qa.shape
    C = buf.shape[2]
    b = buf[0, 0].astype(mx.float32)
    rd = q_pe.shape[-1]
    lat, kpe = b[:, :KV], b[:, KV:KV + rd]
    q = qa[0].astype(mx.float32)                                           # [nh, L, KV]
    sc = q @ lat.T
    if rd:
        sc = sc + q_pe[0].astype(mx.float32) @ kpe.T
    sc = sc * scale                                                        # [nh, L, C]
    pos = off.reshape(-1)[0] + mx.arange(L)
    slot = mx.arange(C)
    vis = slot[None, :] <= pos[:, None]
    if window:
        vis = vis & (pos[:, None] - slot[None, :] < window)
    if kind == 1:
        vis = vis & extra[0, 0]
    if kind == 2:
        ids = extra[0]                                                     # [L, W]
        okid = (ids >= 0) & (ids <= pos[:, None])
        hit = mx.any((ids[:, :, None] == slot[None, None, :]) & okid[:, :, None], axis=1)
        vis = vis & hit
    sc = mx.where(vis[None], sc, -mx.inf)
    if sinks is not None:
        sc = mx.concatenate([sc, mx.broadcast_to(sinks.astype(mx.float32)[:, None, None], (nh, L, 1))], axis=-1)
    p = mx.softmax(sc, axis=-1, precise=True)[..., :C]
    return (p @ lat)[None]


def swa_pool(q3, keys, kpos, pos, pool, sinks, *, window: int, ratio: int, scale: float):
    """The same maths in plain fp32 mx ops on the CPU stream (unit-test oracle). -> [T, H, hd] fp32"""
    with mx.stream(mx.cpu):
        f32 = mx.float32
        q = q3.astype(f32)
        T, H, hd = q.shape
        vis = (kpos[None, :] <= pos[:, None]) & ((pos[:, None] - kpos[None, :]) < window) & (kpos[None, :] >= 0)
        parts, vals = [mx.where(vis[:, None, :], mx.einsum("thd,jd->thj", q, keys.astype(f32)) * scale, -mx.inf)], [keys.astype(f32)]
        if pool is not None and pool.shape[0]:
            pv = (mx.arange(pool.shape[0], dtype=mx.int32)[None, :] + 1) * ratio <= (pos[:, None] + 1)
            parts.append(mx.where(pv[:, None, :], mx.einsum("thd,jd->thj", q, pool.astype(f32)) * scale, -mx.inf))
            vals.append(pool.astype(f32))
        if sinks is not None:
            parts.append(mx.broadcast_to(sinks.astype(f32)[None, :, None], (T, H, 1)))
        p = mx.softmax(mx.concatenate(parts, -1), axis=-1, precise=True)
        o, c = 0, 0
        for v in vals:
            o = o + mx.einsum("thj,jd->thd", p[..., c:c + v.shape[0]], v)
            c += v.shape[0]
        return o
