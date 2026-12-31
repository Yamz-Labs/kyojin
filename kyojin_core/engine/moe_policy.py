"""Backend-neutral MoE dispatch policy (zero framework imports, zero host sync).

Shared across MLX, CUDA, and ROCm backends. Routing decisions depend only on
static problem dimensions, measured per-backend cost constants, and optional
previous-step telemetry (`SkewState`) so decode/verify never synchronize
current-step router indices back to the host.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Optional


@dataclass(frozen=True)
class MoeCostTable:
    """Measured per-backend MoE dispatch thresholds."""

    pf_min: int
    pf_scale: float
    max_pairs: int
    max_pairs_big: int
    hotk: int
    gm_pf_min: int
    gather_step_cap: Optional[int] = None
    auto_skew_min_t: int = 16
    auto_skew_up_max: float = 0.53
    sliced: bool = False
    share_min: float = 0.0        # pairs per expected distinct expert from which one matrix launch per expert beats a decode per pair (0: no such launch)


# Live MLX defaults from kyojin_core/backends/mlx_exl3.py and kyojin_core/ext/mlx/moe.py.
MLX_DEFAULT = MoeCostTable(
    pf_min=96,
    pf_scale=0.0,
    max_pairs=256,
    max_pairs_big=1024,
    hotk=4,
    gm_pf_min=96,
    gather_step_cap=None,
    auto_skew_min_t=16,
    auto_skew_up_max=0.53,
)

CUDA_DEFAULT = MoeCostTable(
    pf_min=64,
    pf_scale=0.0,
    max_pairs=256,
    max_pairs_big=1024,
    hotk=4,
    gm_pf_min=64,
    gather_step_cap=None,
    auto_skew_min_t=16,
    auto_skew_up_max=0.53,
)

ROCM_DEFAULT = MoeCostTable(
    pf_min=64,
    pf_scale=0.0,
    max_pairs=256,
    max_pairs_big=1024,
    hotk=4,
    gm_pf_min=64,
    gather_step_cap=None,
    auto_skew_min_t=16,
    auto_skew_up_max=0.53,
)


_table = lru_cache(maxsize=64)(MoeCostTable)                 # the same thresholds give the same (frozen) table: one lookup per call


def pf_rows(n_experts: int, topk: int, table: MoeCostTable) -> int:
    """Minimum token row count where prefill beats gather."""
    k = max(1, int(topk))
    single = table.max_pairs // k + 1
    return max(int(table.pf_min), single, int(float(table.pf_scale) * int(n_experts) / k))


SHARE_ROWS = 9               # up to 8 rows the decode launches already share an expert between its rows
MLX_SHARE_MIN = 1.9          # GPUs with a matrix unit. Even at 1.9 (24 rows of 128 experts top 8, 48 of 256 top 8), 0.54 x the time at 32 rows of 32 experts top 4


def rows_per_expert(rows: int, topk: int, n_experts: int) -> float:
    """pairs / distinct experts that `rows` rows of an even routing touch: the mean rows of an active expert, 1 when no expert repeats"""
    e, k = max(1, int(n_experts)), max(1, int(topk))
    return rows * k / (e * (1.0 - max(0.0, 1.0 - k / e) ** rows)) if rows > 0 else 0.0


def gather_step(topk: int, table: MoeCostTable) -> int:
    """Maximum rows per gather launch under `table.max_pairs_big`."""
    base = max(1, table.max_pairs_big // max(1, int(topk)))
    cap = int(table.gather_step_cap or 0)
    return max(1, min(base, cap)) if cap > 0 else base


def choose_moe_path(
    rows: int,
    topk: int,
    n_experts: int,
    table: MoeCostTable,
    *,
    exact: bool = False,
    allow_big: bool = True,
    skew=None,
) -> str:
    """Choose one of ``"solo"``, ``"hot"``, ``"grouped"``, or ``"prefill"``.

    Zero host sync: `skew(static) -> prefill?` (SkewState.use_prefill) corrects the static rule from previous steps only (None: static rule).
    `table.sliced`: the caller cuts its decode launches to the pair cap, so the cap does not force the prompt route.
    When `exact=True`, batch-invariant GEMV-only execution is enforced:
    single-row takes ``"solo"`` and multi-row takes ``"grouped"``.
    """
    t = int(rows)
    if t <= 1:
        return "solo"

    if exact:
        return "grouped"

    k = max(1, int(topk))
    e = int(n_experts)
    pairs = t * k
    pair_cap = table.max_pairs_big if allow_big else table.max_pairs

    if pairs > pair_cap and not table.sliced:
        return "prefill"

    if table.share_min > 0 and t >= SHARE_ROWS and rows_per_expert(t, k, e) >= table.share_min:
        return "prefill"

    static = t >= pf_rows(e, k, table)
    if t >= table.auto_skew_min_t and pairs > 0:
        # Pigeonhole guarantee: U <= E, so U/P <= E/P <= auto_skew_up_max for any skew.
        if e > 0 and e <= table.auto_skew_up_max * pairs:
            return "prefill"
        if skew is not None:
            static = skew(static)
    if static:
        return "prefill"

    if table.hotk > 0 and t >= table.hotk and pairs <= pair_cap:
        return "hot"

    return "grouped"


# ---- EXL3 grouped kernels: what a stack needs (ExpertStack metadata, no device byte) --------------------------------------------------------------
_PF_2K = frozenset({3, 4, 5, 6, 7, 8, 10, 12})


def prefill_stack_ok(H: int, I: int, groups, cbk: int, *, has_fused: bool, has_mixed: bool) -> bool:
    """grouped EXL3 prefill: widths multiple of 128, exact half-bit K. One K group with the mul1 codebook (code 0) takes either pipeline; any
    other codebook and mixed-K layers (one GEMM launch per K group) need the fused one-call pipeline (CUDA mma.sync GEMM)."""
    if not (H % 128 == 0 and I % 128 == 0 and all(k * 2 == int(round(k * 2)) and int(round(k * 2)) in _PF_2K for g in groups for k in g)):
        return False
    return (len(groups) == 1 and cbk == 0) or (has_fused and (len(groups) == 1 or has_mixed))


def coop_ctr_len(slots_max: int, bsz_max: int, I: int, Ho: int) -> int:
    """int32 scratch of exl3_moe_coop (exl3_moe_coop_ctr_len in exl3_moe_coop.cuh): completion counters + run table"""
    return slots_max * (I // 128) + bsz_max * (Ho // 128) + 2 + (slots_max + 1) + slots_max


# ---- zero-sync skew estimate (gather vs prefill from the PREVIOUS step's unique-expert ratio) ---------------------------------------------------
class SkewState:
    """per layer: `use_prefill` never reads the current step's routing on the host; it uses the unique / pairs ratio of the
    last step (from the prefill pass's own counters, or from a count launched asynchronously by the last gather step)"""

    def __init__(self):
        self.est = self.last_T = self.pending = None
        self.from_pf = False

    def note(self, unique: int, pairs: int, T: int) -> None:
        if pairs <= 0 or unique <= 0:
            return
        r = unique / float(pairs)
        self.est = (r, T) if self.est is None or self.est[1] != T else (0.5 * self.est[0] + 0.5 * r, T)

    def use_prefill(self, static: bool, *, k: int, T: int, up_max: float, last_pf, count) -> bool:
        """`static` = the answer without an estimate; `last_pf` = the last prefill pass's {"active", "pairs"}; `count()` = launch the
        unique-expert count of this step and return its pending scalar (`.item()` at the next step)"""
        pairs = T * k
        if self.from_pf and last_pf and last_pf.get("active", -1) > 0 and last_pf.get("pairs", 0) > 0:
            self.note(int(last_pf["active"]), int(last_pf["pairs"]), int(self.last_T))
        if self.pending is not None:
            value, p, t = self.pending
            self.pending = None
            self.note(int(value.item()), p, t)
        use = self.est[0] <= up_max if self.est is not None and self.est[1] == T else static
        self.last_T, self.from_pf = T, use
        if not use:
            try:
                self.pending = (count(), pairs, T)
            except Exception:
                self.pending = None
        return use


# ---- multi-expert coop decode kernel: what it takes -----------------------------------------------------------------------------------------------
COOP_ROWS = 32           # V1 default: up to 32 token rows (bounded by 256 slots = rows * top_k)


def coop_rows(topk: int) -> int:
    return max(0, min(COOP_ROWS, 256 // max(1, int(topk))))


def coop_fits(groups, H: int, I: int, rows: int, topk: int, beta: float, linear_beta: float) -> bool:
    """one integral K group, plain / clamped SwiGLU (no SiTU), the rows and slots fit the coop scratch"""
    return (len(groups) == 1 and not beta and not linear_beta and all(float(k).is_integer() for k in groups[0])
            and H % 128 == 0 and I % 128 == 0 and 1 <= rows <= coop_rows(topk))



# ---- decode launch of the rows that share experts (exl3_dec_moe_union) ----------------------------------------------------------------------------------
UNION_SLOTS = 1024                                          # (row, expert) slots of one launch: GROUPS_MAX_SLOTS of ext/csrc/expert_groups.cuh


def union_rows(topk: int, H: int, I: int, floats: int, counters: int) -> int:
    """rows of one launch: its slots, their partial sums (3 parts of k or more for gate + up, 8 at most for down: moe_split of exl3_dec.cu) and arrival counters"""
    parts = lambda K, least: max(least, -(-K // 2048))
    slots = min(UNION_SLOTS, floats // max(2 * parts(H, 3) * I, parts(I, 8) * H), counters // (-(-I // 512) + H // 512))
    return max(1, slots // max(1, int(topk)))


def union_wins(rows: int, topk: int, n_experts: int, bits: float) -> bool:
    """the decode launch of rows grouped by expert beats the prompt launch (a decode per matrix tile), by the (row, expert) pairs per expert of the pack. ROCm,
    decode / prompt time: 0.85-0.92 at 2, 1.0 at 3, 1.08-1.10 at 4 (K 3 and 4); with K 6 0.97 at 2 and 1.06 at 3"""
    return rows * topk <= (3 if bits <= 5 else 2) * n_experts


# ---- EXL3 shared-expert fusions: what they take (shapes / K / codebook only) ----------------------------------------------------------------------
def coop_scratch(rows: int, topk: int, H: int, I: int) -> dict:
    """{buffer: (shape, dtype name)} of exl3_moe_coop for up to `rows` token rows (allocated once per shape, eagerly, shared by the layers)"""
    slots = rows * topk
    return {"had_g": ((slots, H), "half"), "had_u": ((slots, H), "half"), "gu_g": ((slots, I), "half"), "gu_u": ((slots, I), "half"),
            "act": ((slots, I), "half"), "d_out": ((slots, H), "float"), "ctr": ((coop_ctr_len(slots, rows, I, H),), "int")}


_FOLD_K = (2.0, 2.5, 3.0, 4.0)


def shared_fold_fits(H: int, I: int, groups, parts, *, act_beta: float = 0.0, act_lb: float = 0.0) -> bool:
    """the shared expert can ride exl3_dec_moe_shared: one K group of the dense set, widths multiple of 512, and `parts` = (trellis shape[:2], K,
    codebook ok) of its gate / up / down, each 4 bpw with the stack's codebook and the routed experts' widths (SwiGLU or SiTU)"""
    if act_beta < 0.0 or (act_lb != 0.0 and act_beta == 0.0):
        return False
    if H % 512 or I % 512 or len(groups) != 1 or not all(k in _FOLD_K for k in groups[0]):
        return False
    want = ((H // 16, I // 16), (H // 16, I // 16), (I // 16, H // 16))
    return all(k == 4.0 and cb_ok and tuple(shape) == w for (shape, k, cb_ok), w in zip(parts, want))


def shared_chain_fits(gate, up, down, H: int) -> bool:
    """three bound linears (`inner` = served kernel, kin / nout) chain H -> I -> H, gate and up of equal width"""
    return (all(getattr(o, "inner", None) is not None for o in (gate, up, down)) and gate.kin == H and up.kin == H and down.nout == H
            and gate.nout == up.nout and down.kin == gate.nout)


class ExpertPolicy:
    """the routed-expert thresholds of one expert object, as class attributes (a test or an exact mode overrides them per class / instance).
    A subclass gives `_max_pairs()` -> (MAX_PAIRS, MAX_PAIRS_BIG) of its gather kernel and `_skew_default()` (the process-wide auto-skew switch)."""
    PF_MIN = MLX_DEFAULT.pf_min                # prefill floor: single MoeGather(max_pairs=1024) beats MoePrefill by 1.73x at K=48; prompt chunks (>=96) stay on MoePrefill
    PF_SCALE = MLX_DEFAULT.pf_scale
    GATHER_STEP = MLX_DEFAULT.gather_step_cap
    AUTO_SKEW = None                           # None = follow the process-wide switch (KYOJIN_MOE_AUTO_SKEW); True/False overrides
    AUTO_SKEW_MIN_T = MLX_DEFAULT.auto_skew_min_t            # below this T, gather stays untouched (zero overhead on decode/small verify)
    AUTO_SKEW_UP_MAX = MLX_DEFAULT.auto_skew_up_max          # crossover U/P <= 0.53 (avg >= ~1.89 rows/active expert): prefill beats gather

    @classmethod
    def _policy_table(cls, skew: bool = True) -> MoeCostTable:
        """skew False: neither the pigeonhole bound nor the estimate, the static rule alone"""
        return _table(int(cls.PF_MIN), float(cls.PF_SCALE), *cls._max_pairs(), MLX_DEFAULT.hotk, MLX_DEFAULT.gm_pf_min, cls.GATHER_STEP,
                      int(cls.AUTO_SKEW_MIN_T) if skew else 1 << 62, float(cls.AUTO_SKEW_UP_MAX), True, float(cls._share_min()))

    @classmethod
    def _share_min(cls) -> float:
        return 0.0

    @classmethod
    def pf_rows(cls, n_expert, k):
        return pf_rows(n_expert, k, cls._policy_table())

    @classmethod
    def gather_step(cls, k):
        return gather_step(k, cls._policy_table())

    def _auto_skew_on(self):
        return bool(self._skew_default()) if self.AUTO_SKEW is None else bool(self.AUTO_SKEW)
