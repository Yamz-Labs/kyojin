"""Backend-agnostic arming pieces shared by mlx_batch.Wave.lone_arm / lone_round, mlx_batch.Wave and torch GraphSpec."""
import collections
import time

from kyojin_core.engine.lanes import reply_counts


def engine_prior(eng):
    """the engine-level BreakEven memory (policy.BreakEvenPrior), created on first use: the gate state carried across the engine's requests"""
    if getattr(eng, "_be_prior", None) is None:
        from .policy import BreakEvenPrior
        eng._be_prior = BreakEvenPrior()
    return eng._be_prior


def spend_prior(eng, key, n_gen) -> None:
    """a request the prior kept plain whole (key from engine._prior_plain) spends its generated tokens off the prior's cooldown"""
    if key is not None:
        eng._be_prior.spend(key, n_gen)


def close_extra(eng, dr, dp, ctl, counts, plain, wall, plain_ph, ph0) -> dict:
    """a speculative run's end: its reply counts + log line (rounds / drafted / accepted `counts`, gate + phase notes), the controller's counters,
    and BreakEven's end state -> the engine's stats and prior (dp.close())"""
    be = dp.be
    r, d, a = counts
    extra = reply_counts(r, d, a, getattr(dr, "name", "mtp"))
    if r:
        eng.log(f"mlx engine: spec {extra['spec']} rounds {r} drafted {d} accepted {a} "
                f"(accept rate {a / max(1, d):.3f}, mean accepted/round {a / r:.2f}, tau {extra['spec_tau']})"
                + gate_note(be, eng.stats, plain, wall, plain_ph)
                + phase_note(eng.stats, ph0, r, plain, (dp.cost or eng.spec_cost) if ctl is None else ctl.cost))
    if ctl is not None:
        extra.update(spec_policy=True, spec_plain_rounds=ctl.n["plain_rounds"], spec_off_rounds=ctl.n["off_rounds"], spec_probes=ctl.n["probes"],
                     spec_depths=dict(collections.Counter(ctl.hist_d)))
    dp.close()
    if be is not None:
        extra.update(be.stats())
        for k in ("be_off", "be_off_rounds", "be_probes", "be_probe_won", "be_prior"):
            eng.stats[k] = eng.stats.get(k, 0) + be.n[k]
    return extra


class TapQueue:
    """the taps of one-row / plain rounds, queued for the drafter's head and fed to it as ONE block (a catch-up): on a drafter round, at the
    run's end, or once `limit` pieces wait. `concat(list) -> rows` is the backend's row concatenation; `caught` counts the rows flushed since reset"""

    def __init__(self, concat, limit: int = 64):
        self.rows, self.concat, self.limit, self.caught = [], concat, limit, 0

    def add(self, dr, taps) -> None:
        self.rows.append(taps)
        if len(self.rows) >= self.limit:
            self.flush(dr)

    def flush(self, dr) -> None:
        if self.rows:
            self.caught += sum(int(p.shape[0]) for p in self.rows)
            pt = self.rows[0] if len(self.rows) == 1 else self.concat(self.rows)
            self.rows.clear()
            dr.feed(pt)


def record_spec_round(eng, n_draft, n_acc, t0, t1, t2, t3, ahead_s: float = 0.0) -> None:
    """a speculative round's engine stats: host wall ms per phase (draft t0..t1 incl. propose up to the drafted-token sync minus verify_ahead
    launch wall, verify t1..t2 incl. the accept rule plus verify_ahead launch wall, feed t2..t3: builds the tap-feed graph only, its GPU cost lands
    in draft), round / drafted / accepted counts, calibration trace"""
    S = eng.stats
    if getattr(eng, "_cal_rounds", None) is not None:
        eng._cal_rounds.append((n_draft, (time.perf_counter() - t0) * 1e3))
    S["spec_draft_ms"] += max(0.0, (t1 - t0) - ahead_s) * 1e3
    S["spec_verify_ms"] += ((t2 - t1) + ahead_s) * 1e3
    S["spec_feed_ms"] += (t3 - t2) * 1e3
    S["spec_rounds"] += 1
    S["spec_drafted"] += n_draft
    S["spec_accepted"] += n_acc


def record_plain_step(eng, ms) -> None:
    """one pipelined plain token's engine stats: its host wall ms count as verify time, one round, one pipelined-plain token"""
    S = eng.stats
    S["spec_verify_ms"] += ms
    S["spec_rounds"] += 1
    S["spec_pipelined_plain"] = S.get("spec_pipelined_plain", 0) + 1


def is_copy_only(dr) -> bool:
    """headless CopyDrafter(copy_only=True): drafts nothing per round, the controller's copies are the drafts"""
    return bool(getattr(dr, "copy_only", False))


def taps_reach(tail, n: int, need: int) -> bool:
    """the kept tap tail (first row, pieces, rows) ends at prompt row n and holds the `need` rows a head arms on"""
    return tail is not None and tail[0] + tail[2] == n and tail[2] >= need


def controller_capable(dr) -> bool:
    """the measured depth controller (policy.SpecController) can drive it: copy-only, or a drafter with propose_conf
    whose head does not ask for the per-request RateDepth gate"""
    return is_copy_only(dr) or (callable(getattr(type(dr), "propose_conf", None)) and not getattr(getattr(dr, "head", None), "use_depth_gate", False))


def controlled(pick, dr=None) -> bool:
    """may the measured controller drive this request: greedy, or sampled with the exact accept rule (sampler.sampled_spec: no penalties, no grammar).
    A seed too: its text does not depend on what is drafted (sampler.Pick.ahead). A penalized request keeps the fixed depth (it drafts, but the controller
    was never measured with the host rule its rows take). So does a sampled request on a block drafter `dr`:
    served on a 15-draft block, the measured depth lost 30 % of an edit's decode rate against the fixed block. Not where the head cannot rank its drafts
    with the request's noise (`ranks` False): its deep drafts miss (7-draft block on MLX, fixed 4: 26 % accepted, 44 / 50 tok/s; measured depth 51 / 57)"""
    from .sampler import sampled_spec
    if pick is None:
        return True
    from .policy import _drafter_block
    return sampled_spec(pick) and not getattr(pick.sp, "penalized", False) and not (_drafter_block(dr) and getattr(getattr(dr, "head", None), "ranks", True))


def spec_controller(dr, cap: int, cost, key, pick=None, *, conf: bool = True, head_depth: int = 1, clock=None):
    """THE measured depth controller of one request (policy.SpecController), every decoder: depth 0 .. cap per round from measured
    acceptance x measured cost, plain rounds when drafting does not pay. A copy-only drafter has no head: the controller's copies are the
    drafts. None = fixed depth (controlled(pick) refuses, nothing to draft, KYOJIN_SPEC_POLICY=0). A sampled request
    learns in its own cost table: its passes return rows of logits, a greedy request must not read their prices"""
    from . import policy as P
    if not controlled(pick, dr) or cap <= 0 or not P.policy_enabled():
        return None
    P.load_shared_cost(cost, key)                                  # a decoder that was not warmed reads the process's frozen table
    if pick is not None:
        cost = cost.sampled()
    head = not is_copy_only(dr)
    return P.SpecController(P.capped_config(dr, cap), head_depth=head_depth, cost=cost, conf=conf and head, clock=clock, head=head)


def freeze_cost(cost, key, depth: int, calibrate) -> tuple:
    """KYOJIN_SPEC_POLICY_FROZEN: the frozen cost table of a decoder that verifies up to depth + 1 rows (policy.freeze_shared: the process's
    table, the shipped / saved json, else calibrate()) -> (table, its source); (None, None) = frozen mode off or nothing drafted"""
    from . import policy as P
    if not P.frozen_mode() or depth <= 0:
        return None, None
    if cost.frozen:
        return cost.to_dict(), P.COST_SOURCE.get(key)
    return P.freeze_shared(cost, key, set(range(1, int(depth) + 2)), calibrate)


def median_pass(once, warm: int = 1, reps: int = 5) -> tuple:
    """the warm price of one pass: once() -> a tuple of seconds; `warm` untimed runs (traces, captures), then the median of `reps`, per field"""
    for _ in range(warm):
        once()
    return tuple(sorted(xs)[reps // 2] for xs in zip(*[once() for _ in range(reps)]))


def gate_note(be, stats, req_plain, req_wall, ph) -> str:
    """reply-log note: plain tokens, cold-start gate / BreakEven verdicts, prior skips, wall ms per token per round kind"""
    try:
        n = getattr(be, "n", None) or {}
        return (f" | gate plain_tokens {req_plain} cold_gate {int(n.get('be_cold', 0))} be_state {getattr(be, 'state', None)} "
                f"prior_plain_skips {int(stats.get('spec_prior_plain', 0))} spec_rounds_total {int(stats.get('spec_rounds', 0))} "
                "wall_ms_per_token " + " ".join(f"{k} {v[0] / v[1]:.2f}({v[1]})" for k, v in req_wall.items() if v[1])
                + (" plain_ph_ms_per_tok launch %.2f wait %.2f book %.2f emit %.2f" % tuple(x / ph[4] for x in ph[:4]) if ph[4] else ""))
    except Exception:                                                  # noqa: BLE001
        return ""


def phase_note(stats, ph0, rounds, plain, cm) -> str:
    """reply-log note: host wall ms per speculative round (draft / verify / feed) and cost_v = the row prices the depth choice reads
    (CostModel.verify: a cold first pass still in cm.v is not one)"""
    try:
        d = [(stats.get(k, 0.0) - a) / max(1, rounds - plain) for k, a in zip(("spec_draft_ms", "spec_verify_ms", "spec_feed_ms"), ph0)]
        return (" | per_spec_round_ms draft %.2f verify+plain %.2f feed %.2f | cost_v %s fill %s step %s"
                % (d[0], d[1], d[2], {k: round(cm.verify(k), 2) for k in sorted(cm.v)}, cm.fill_price(), cm.step))
    except Exception:                                                  # noqa: BLE001
        return ""
