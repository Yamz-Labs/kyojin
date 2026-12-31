from kyojin_core.kv.window_policy import first_key, ring_spans


def static_kv_cap(need, window, ring, ctx=None):   # fresh static KV rows (CUDA + ROCm): SWA ring = window + 1024 slack (row = pos % cap), else the live-growth cap (ctx: state["max_ctx"])
    from kyojin_core.kv.live import lane_cap
    return int(window) + 1024 if ring else lane_cap(need, 0, ctx)


def alloc_static_kv(state, lib, n_kv, head_dim, need, window, ring, device, dtype=None):   # fresh zeroed {kk, vv} (fp16 unless dtype); a ring layer records its cap and window
    cap = static_kv_cap(need, window, ring, state.get("max_ctx"))
    state["kk"] = lib.zeros(n_kv, cap, head_dim, dtype=dtype or lib.half, device=device)
    state["vv"], state["n"] = lib.zeros_like(state["kk"]), 0
    state.pop("_ring_hi", None)                                     # the watermark of an earlier ring (state_iface._ring_top)
    if ring:
        state["_ring"], state["_ring_win"] = cap, int(window)


def ensure_static_kv(state, lib, n_kv, head_dim, need, window, ring, device):
    """fp16 static {kk, vv} [n_kv, cap, head_dim] with room for `need` rows: first call allocates, later calls grow (a ring never grows)"""
    if state.get("kk") is None:
        alloc_static_kv(state, lib, n_kv, head_dim, need, window, ring, device)
    elif state["kk"].shape[1] < need and not state.get("_ring"):
        from kyojin_core.kv.live import ensure_rows
        ensure_rows(state, ("kk", "vv"), need, state.get("n", 0))


def write_window_kv(state, lib, k_new, v_new, pos0, window, swa):
    """append T rows (k_new / v_new [T, n_kv, d], stored in the store's dtype) at pos0 of the static store (into the ring when the layer is one) and set state['n'];
    -> (kk, vv, lo): the keys the T queries read; lo = position of the first one (SWA skips keys older than the first query's window)"""
    T = k_new.shape[0]
    need, dev = pos0 + T, state["kk"].device
    kn, vn = k_new.permute(1, 0, 2).to(state["kk"].dtype), v_new.permute(1, 0, 2).to(state["vv"].dtype)
    lo = first_key(pos0, T, window) if swa else 0
    if state.get("_ring"):
        cap = int(state["_ring"])
        idx = lib.arange(lo, pos0, device=dev) % cap                           # the window rows already in the ring, oldest first
        kk, vv = lib.cat([state["kk"][:, idx], kn], 1), lib.cat([state["vv"][:, idx], vn], 1)
        for a, b in ring_spans(pos0, T, cap):
            at = (pos0 + a) % cap
            state["kk"][:, at:at + b - a], state["vv"][:, at:at + b - a] = kn[:, a:b], vn[:, a:b]
    else:
        state["kk"][:, pos0:need] = kn
        state["vv"][:, pos0:need] = vn
        kk, vv = state["kk"][:, lo:need], state["vv"][:, lo:need]
    state["n"] = need
    return kk, vv, lo


def ring_put(state, k_new, v_new, pos):
    """write T rows (k_new / v_new [T, n_kv, d]) at pos % cap of the ring, device positions only"""
    at = pos % int(state["_ring"])
    state["kk"].index_copy_(1, at, k_new.permute(1, 0, 2).to(state["kk"].dtype))
    state["vv"].index_copy_(1, at, v_new.permute(1, 0, 2).to(state["vv"].dtype))


def ring_step_rows(state, lib, k_new, v_new, pos, window):
    """a decode / verify step on a ring store with device positions only (no host read, one shape at every position: capture-safe): T contiguous rows
    are written at pos % cap; -> (kk, vv [n_kv, window - 1 + T, d], their positions, oldest first). A position < 0 is a key that does not exist yet"""
    cap, T = int(state["_ring"]), k_new.shape[0]
    kn, vn = k_new.permute(1, 0, 2).to(state["kk"].dtype), v_new.permute(1, 0, 2).to(state["vv"].dtype)
    k_pos = pos[:1] + lib.arange(1 - int(window), T, device=pos.device)
    old = k_pos[:-T] % cap
    kk, vv = lib.cat([state["kk"].index_select(1, old), kn], 1), lib.cat([state["vv"].index_select(1, old), vn], 1)
    ring_put(state, k_new, v_new, k_pos[-T:])
    return kk, vv, k_pos


class LowRankBias:
    """rel_bias_table output kept factored for prefill rows: bias = R [T, nh, RK] @ tbl [RK, extent]. The attention kernel builds it per tile instead of
    reading a materialized [T, nh, extent] fp32 table (201 MB / layer at T 2048); any other use materializes it."""
    __slots__ = ("R", "tbl", "_full")

    def __init__(self, R, tbl):
        self.R, self.tbl, self._full = R, tbl, None

    def materialize(self):
        if self._full is None:
            self._full = self.R @ self.tbl.to(self.R.dtype)
        return self._full

    def batch_len(self):
        return self.R.shape[0]

    def batch_rows(self, lo, hi):
        """rows lo:hi (one session of a run_batch): the same factors, so its table = those rows of this one"""
        return LowRankBias(self.R[lo:hi], self.tbl)

    def batch_take(self, idx):
        """the rows `idx` (a device index), factored as well"""
        return LowRankBias(self.R[idx], self.tbl)

    def __getattr__(self, name):
        return getattr(self.materialize(), name)
