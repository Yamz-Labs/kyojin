"""Row-exact kernels for the speculative verify pass (MlxGraphSpec): a row of a K+1 row block must get the bits it gets alone (T=1 decode), else every near-tie (router top-k, argmax) can flip
and the speculative text differs from plain greedy. First Mac A/B (n-gram drafter): greedy NOT identical on 3/8 prompts. Cause found by reading the kernels (numeric, not a logic bug):

  1. EXL3 dense linears (kyojin_mlx.exl3_linear): rows 1..4 = GEMV launch (a row keeps its solo bits), rows > 4 = MMA GEMV / fused NAX / decode + matmul ("NAX rounds like fp16 matmul: a row differs
     from its solo bits at 1e-3 relative"). A verify of depth >= 4 (5+ rows) is in that class. Fix = what kyojin_mlx.rows.enable does for multi-user decode: ROWS_NAX off + ROW_SPLIT_MAX = 4 * MAX_ROWS
     (rows 5..16 run as GEMV launches of <= 4 rows).
  2. Routed experts (Exl3MlxExperts -> MoeGather): the k-split follows the row count (pin_rows); pin_rows = 1 gives the 1-row call's split; MoePrefill (sorted groups, rows >= PF_MIN) is a different
     summation order: PF_MIN = 9 keeps the 2..8 row verify on the gather path (prompt chunks stay on the prefill path).
  3. fp32 matmuls on the Apple GPU round their inputs (~8e-4 relative) and GEMV (1 row) vs GEMM (T rows) round differently: swa_pool attention scores and the fp32 router logits go through mm32,
     whose KYOJIN_FP32_MM=exact hi/lo split gives the same value for any row count (FAST = False).

apply() sets all of it once, BEFORE the first step is traced / compiled (the module constants are read at trace time); idempotent; returns what it changed. Cost: 5..8 verify rows = two GEMV launches
instead of one NAX launch, the hi/lo split attention (3 matmuls), router split: expect a few % on the verify pass, to be measured in the A/B (`tools/mac_spec_ab.py --no-exact` skips it).
The plain T=1 run must use the same settings (the A/B script applies it before BOTH runs), otherwise "off" and "on" are compared across numeric modes.
Not covered (residual numeric differences, GPU A/B will tell): mx.matmul-based small ops outside these (mHC gate matmuls, MLA decode scores), fused-row kernels with KYOJIN_FUSE_ROWS."""
from __future__ import annotations

import contextlib


_DEPTH = [0]


@contextlib.contextmanager
def scope():
    """The row-exact settings of apply(), for the duration of ONE verify call only (T=1 decode and prefill outside it keep the fast default kernels: apply() slows T=1 to 17.2 tok/s because
    FAST=False patches T=1 too). Settings are restored on exit, also on an exception. Re-entrant. A compiled program traced inside the scope keeps its traced kernels, so compile the verify
    row counts inside it (the Mac spec verify is the only caller)."""
    if _DEPTH[0]:
        _DEPTH[0] += 1
        try:
            yield
        finally:
            _DEPTH[0] -= 1
        return
    from kyojin_core.backends import mlx_swa_pool
    from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts
    saved = {"fast": mlx_swa_pool.FAST, "pin": Exl3MlxExperts.PIN_ROWS, "pf": Exl3MlxExperts.PF_MIN, "el": None, "moe": None}
    try:
        from kyojin_core.engine.kernel_load import load_mlx_kernel as _km
        EL = _km("exl3_linear").Exl3Linear
        saved["el"] = (EL, EL.ROWS_NAX, EL.ROW_SPLIT_MAX)
    except ImportError:
        pass
    try:
        from kyojin_core.engine.kernel_load import load_mlx_kernel as _km
        MOE = _km("moe")
        if hasattr(MOE, "EXACT_MODE"):
            saved["moe"] = (MOE, MOE.EXACT_MODE)
    except ImportError:
        pass
    _DEPTH[0] = 1
    try:
        apply()
        yield
    finally:
        _DEPTH[0] = 0
        mlx_swa_pool.FAST = saved["fast"]
        Exl3MlxExperts.PIN_ROWS, Exl3MlxExperts.PF_MIN = saved["pin"], saved["pf"]
        if saved["el"] is not None:
            EL, EL.ROWS_NAX, EL.ROW_SPLIT_MAX = saved["el"][0], saved["el"][1], saved["el"][2]
        if saved["moe"] is not None:
            MOE, MOE.EXACT_MODE = saved["moe"][0], saved["moe"][1]


def apply() -> dict:
    from kyojin_core.backends import mlx_swa_pool
    from kyojin_core.backends.mlx_exl3 import Exl3MlxExperts
    from kyojin_core.engine.kernel_load import load_mlx_kernel as _km
    done = {}
    if mlx_swa_pool.FAST:
        mlx_swa_pool.FAST = False
        done["fp32_mm"] = "exact"
    if Exl3MlxExperts.PIN_ROWS != 1 or Exl3MlxExperts.PF_MIN < 9:
        Exl3MlxExperts.PIN_ROWS, Exl3MlxExperts.PF_MIN = 1, max(Exl3MlxExperts.PF_MIN, 9)
        done["experts"] = {"pin_rows": 1, "pf_min": Exl3MlxExperts.PF_MIN}
    try:
        MOE = _km("moe")
        if hasattr(MOE, "EXACT_MODE") and not MOE.EXACT_MODE:
            MOE.EXACT_MODE = True
            done["moe_hotk"] = 0
    except ImportError:
        pass
    try:
        EL = _km("exl3_linear").Exl3Linear
    except ImportError:                                                     # kyojin_mlx not on the path (CPU tests): nothing to set
        return done
    row_split = 4 * EL.kn.MAX_ROWS
    if EL.ROWS_NAX or EL.ROW_SPLIT_MAX < row_split:
        EL.ROWS_NAX, EL.ROW_SPLIT_MAX = False, max(EL.ROW_SPLIT_MAX, row_split)
        done["exl3_linear"] = {"rows_nax": False, "row_split_max": EL.ROW_SPLIT_MAX}
    return done
