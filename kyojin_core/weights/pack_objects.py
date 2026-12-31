# SPDX-License-Identifier: MIT
"""Grouped weight objects of the pack providers (weights/pack_bind): quantised expert stacks, packed experts, fused-group members.
Array work goes through an OpTable `o` (graph/ops.py); the kernel objects (DevPack, ForeignSwitchGLU, gather matmul) come from the
ArrayKit (weights/array_bind) or from the leaf methods of the backend subclass."""
from __future__ import annotations


from kyojin_core.graph.block_math import glu_act
from kyojin_core.graph.expert_pass import ExpertPass, Slots

from .pack_descriptor import ROUTE_EXACT, stack_mxfp4_experts_np, validate_gguf_stack
from .pack_ops import fmt_view


def eval_devpack(o, dev) -> None:
    """force the device arrays of a DevPack now"""
    o.eval(*[a for a in (dev.qs, dev.meta, dev.gs, getattr(dev, "hi", None)) if o.is_tensor(a)])


class _SwitchStack:
    """One expert role as a V1 DevPack; `switch(gate, up, clamp)` builds the V1 ForeignSwitchGLU over the three roles once (the moe_experts contract)."""

    def materialize(self) -> None:
        """build the resident DevPack now (load time) instead of at the first moe_experts call"""
        self._devpack()

    def switch(self, gate, up, clamp: float = 0.0):
        lim = float(clamp) if clamp > 1e-6 else None
        key = (gate, up, lim)
        if key not in self._sw:
            FL = self.kit.foreign_linear()
            self._sw[key] = FL.ForeignSwitchGLU(gate._devpack(), up._devpack(), self._devpack(), limit=lim)
        return self._sw[key]


class StExpertStack(_SwitchStack):
    """Per-expert quantised safetensors experts of one role bound as ONE stacked V1 DevPack of the per-expert V1 Packs."""
    _is_st_expert_stack = True

    def __init__(self, owner, names: list):
        self._owner, self._names = owner, list(names)
        self._dp = None
        self._sw: dict = {}

    @property
    def kit(self):
        return self._owner.kit

    def packs(self):
        from .pack_bind import read_st_expert_packs
        return read_st_expert_packs(self._owner, self._names)

    def _devpack(self, packs=None):
        """packs: the Packs already read (the provider's materialize reads the next stack's while this one builds), else read here."""
        if self._dp is None:
            dp = self.kit.foreign_linear().DevPack(self.packs() if packs is None else packs)
            eval_devpack(self.kit.o, dp)
            self._dp = dp
        return self._dp


class GgufStack(_SwitchStack):
    """Stacked GGUF experts [E, out, in] of one role (F_NOCACHE read); used as `kit.bound(GgufStack)`."""
    _is_gguf_stack = True
    kit = None

    def __init__(self, tensor, pool=None):
        validate_gguf_stack(tensor.shape, int(tensor.nbytes), tensor.name, type(self).__name__)
        self.t = tensor
        self._pool = pool
        self._dp = None
        self._sw: dict = {}

    def _devpack(self):
        if self._dp is not None:
            return self._dp
        from . import pack_bind as PB
        GF, FL = self.kit.foreign_gguf(), self.kit.foreign_linear()
        E, n_out, k_in = (int(v) for v in self.t.shape)
        exp_bytes = int(self.t.nbytes) // E
        row_bytes = exp_bytes // n_out
        tn = self.t.fmt.upper()
        if self.t.loc is not None and self._pool is not None and PB._NOCACHE:
            path, base = self.t.loc

            def pack(e):
                return GF.to_pack(tn, fmt_view(self._pool.pread(path, base + e * exp_bytes, exp_bytes), (n_out, row_bytes)), k_in)
        else:
            raw_mv = PB._raw_bytes(self.t, self._pool) if self._pool is not None else memoryview(self.t.view()).cast("B")
            raw = fmt_view(raw_mv, (E, n_out, row_bytes))

            def pack(e):
                return GF.to_pack(tn, raw[e], k_in)
        dp = FL.DevPack(FL.pmap(pack, range(E)) if hasattr(FL, "pmap") else [pack(e) for e in range(E)])
        eval_devpack(self.kit.o, dp)
        self._dp = dp
        return dp


class QuantStack:
    """Stacked MLX-format quantised experts (mlx-lm SwitchGLU / QuantizedSwitchLinear: `switch_mlp.{gate,up,down}_proj` [E, out, in/packing]);
    switch() gives the same callable contract as GgufStack (x [T, H], sel [T, K] -> [T, K, H]) through `ql.gather_mm`, as mlx-lm computes it."""

    def __init__(self, ql):
        self.q = ql
        self._sw = {}

    def switch(self, gate: "QuantStack", up: "QuantStack", clamp: float = 0.0):
        lim = float(clamp) if clamp > 1e-6 else None
        key = (id(gate), id(up), lim)
        if key not in self._sw:
            def sw(x, sel, _g=gate, _u=up, _d=self, _lim=lim):
                o = _d.q.o
                xe = x[..., None, None, :]
                g, u = _g.q.gather_mm(xe, sel), _u.q.gather_mm(xe, sel)
                if _lim is not None:
                    g, u = o.minimum(g, _lim), o.clip(u, -_lim, _lim)
                h = o.fused("pack.swiglu", lambda a, b: o.silu(a) * b)(g, u)      # one fused kernel where the framework compiles
                return _d.q.gather_mm(h, sel)[..., 0, :]
            self._sw[key] = sw
        return self._sw[key]


class PackedExpertsBase(ExpertPass):
    """all experts of a layer, mxfp4 packed (weights uint32 [E, N, K/8], scales uint8 [E, N, K/32]); __call__(x, sel, w) = SiTU expert FFN,
    weighted sum. The subclass gives `o`, `SORT_MIN` and the grouped gather matmul `_qmm(x, which, idx, sorted)`.
    graph/expert_pass on the whole stack: from SORT_MIN slots (the generic stacked-experts threshold) the T*k slots are grouped by expert and the
    gather matmul runs sorted (one grouped GEMM per expert run) instead of one 1-row GEMV per slot (order None)."""
    _census_role = "experts"
    packed = True
    inner = ("w1", "w3")

    def __init__(self, src, layer, n_expert, beta, linear_beta):
        self.beta, self.lb = beta, linear_beta
        w_np, s_np = stack_mxfp4_experts_np(src, layer, n_expert)
        self.W = {k: self.o.put(v) for k, v in w_np.items()}
        self.S = {k: self.o.put(v) for k, v in s_np.items()}

    def sort(self, x, sel, w):
        T, k = sel.shape
        idx = self.o.cast(sel, "uint32")
        if T * k < self.SORT_MIN:
            return Slots(T, k, None, idx, x[:, None, None, :], w)
        flat = idx.reshape(-1)
        order = self.o.argsort(flat)
        return Slots(T, k, order, flat[order], x[order // k][:, None, :], w)

    def decode(self, role, s, c):
        return "w2" if role == "down" else role                      # the gather matmul reads the packed stack

    def mm(self, role, which, s, c, rows):
        return self.o.cast(self._qmm(rows, which, s.ids, s.order is not None), "float32")

    def act(self, s, c, g, u):
        return self.o.cast(glu_act(self.o, g, u, "situ", self.beta, self.lb), self.o.dtype_of(s.xs))

    def combine(self, s, ys):
        o, y = self.o, ys[0]
        y = y[:, :, 0, :] if s.order is None else y[:, 0, :][o.argsort(s.order)].reshape(s.T, s.k, -1)
        return o.cast((y * o.cast(s.w, "float32")[:, :, None]).sum(1), o.dtype_of(s.xs))

    def __call__(self, x, sel, w):
        return self.run(x, sel, w)


_EXACT: dict = {}


def exact_member_cls(FL):
    """V1 GroupMember that serves itself alone (V1 _alone: its own rows of the group bytes, copied once on first use) at the row counts where
    the vendored V1 dispatch would give it another kernel than the group's (_route), so every output equals the member's unfused linear."""
    cls = _EXACT.get(FL)
    if cls is None:
        class ExactMember(FL.GroupMember):
            def __init__(self, grp, i, src, alone: frozenset):
                super().__init__(grp, i, src)
                self._alone_rows, self._alone_big = alone, any(R > ROUTE_EXACT for R in alone)

            def __call__(self, x):
                R = 1
                for d in x.shape[:-1]:
                    R *= int(d)
                if R in self._alone_rows or (R > ROUTE_EXACT and self._alone_big):
                    self._g.drop(self._i, x)
                    return self._alone(x)
                return super().__call__(x)

        cls = _EXACT[FL] = ExactMember
    return cls
