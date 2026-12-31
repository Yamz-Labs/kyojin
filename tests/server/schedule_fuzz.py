"""One engine, driven by hand on the calling thread: a schedule is a list of ("submit", ids, max_new, stop ids) / ("cancel", k) / ("step",) / ("exclusive",), so a failing
interleaving replays exactly and shrinks. Every request that was not cancelled must give the tokens it gives alone; nothing may be left behind."""
from __future__ import annotations

import random

from tests.server import many_users as MU


def drain(h):
    toks, end = [], None
    while not h.events.empty():
        ev = h.events.get_nowait()
        if ev[0] == "tok":
            toks.append(ev[1])
        else:
            assert end is None, "two terminal events"
            end = (ev[1], ev[2])
    return toks, end


def make(mp, kind, slots, spec):
    eng, solo = MU.ENGINES[kind](mp, slots, spec, 0.0)
    logs = []
    eng.log = lambda *a: logs.append(" ".join(map(str, a)))
    eng._load()
    eng._warm_up()
    getattr(eng, "after_load", lambda: None)()
    return eng, solo, logs


def faults(mp, eng, kind) -> dict:
    """the device calls of the toy engine, made to fail: {"in": k, "msg": text} = the k-th call from now raises, once (before its rows are written)"""
    plan = {"in": 0, "hit": 0, "msg": ""}

    def failing(fn):
        def run(*a, **k):
            if plan["in"]:
                plan["in"] -= 1
                if not plan["in"]:
                    plan["hit"] += 1
                    raise RuntimeError(plan["msg"])
            return fn(*a, **k)
        return run
    if kind == "torch":
        for name in ("step_mixed", "decode_batch", "_run", "open"):
            mp.setattr(eng.pool, name, failing(getattr(eng.pool, name)))
    else:
        from kyojin_core.backends import mlx_batch_decode as BD
        for name in ("batch_step", "batch_launch", "batch_prefill", "batch_verify"):
            mp.setattr(BD, name, failing(getattr(BD, name)))
        cls = type(eng.st)
        for name in ("step", "prefill"):
            mp.setattr(cls, name, failing(getattr(cls, name)))
    return plan


def play(mp, kind, slots, spec, ops, max_steps=4000) -> list:
    """what went wrong (empty: nothing)"""
    eng, solo, logs = make(mp, kind, slots, spec)
    hs, bad, ran = [], [], []
    plan = faults(mp, eng, kind) if any(op[0] == "fault" for op in ops) else {"hit": 0}

    def step():
        if eng.ctl and not eng._busy():
            eng._run_ctl()
        else:
            eng._guarded_step()
    for op in ops:
        if op[0] == "submit":
            hs.append((op, eng.submit(list(op[1]), max_new=op[2], stop_ids=op[3])))
        elif op[0] == "cancel" and op[1] < len(hs):
            hs[op[1]][1].cancel()
        elif op[0] == "exclusive":
            from kyojin_core.server.slot_files import Exclusive
            eng.ctl.append(Exclusive(lambda: ran.append(eng._busy())))
        elif op[0] == "fault":
            plan["in"], plan["msg"] = op[1], op[2]
        elif op[0] == "step":
            step()
    n = 0
    while (eng.q or eng._busy() or eng.ctl) and n < max_steps:
        step()
        n += 1
    if n >= max_steps:
        bad.append(f"stuck: queue {len(eng.q)} busy {eng._busy()} ctl {len(eng.ctl)}")
    if any(ran):
        bad.append("an exclusive action ran beside a request")
    if eng.cur is not None:
        bad.append(f"cur left: {eng.cur.sid}")
    errors = 0
    for i, (op, h) in enumerate(hs):
        toks, end = drain(h)
        want = [ord(c) for c in solo(op[1], op[2])]
        cut = next((k for k, t in enumerate(want) if t in op[3]), None)
        full = want if cut is None else want[:cut]
        if end is None:
            bad.append(f"request {i}: no terminal event")
        elif end[0] == "cancelled" and h.cancelled.is_set():
            if toks != full[:len(toks)]:
                bad.append(f"request {i}: cancelled after wrong tokens {toks} (alone {full})")
        elif end[0] in ("error", "memory") and plan["hit"]:                        # it was in flight when the device call failed
            errors += 1
            if toks != full[:len(toks)] or not end[1].get("error"):
                bad.append(f"request {i}: error {end[1]} after {toks} (alone {full})")
        elif end[0] != ("length" if cut is None else "stop") or toks != full:
            bad.append(f"request {i}: {end[0]} {end[1].get('error', '')} {toks} (alone {full})")
    if errors > plan["hit"] * (slots + 1):
        bad.append(f"{errors} requests ended by {plan['hit']} failed device calls")
    pool = getattr(eng, "pool", None)
    if pool is not None:
        extra = set(pool.sess) - {eng.sid} - {e[0] for e in eng.kept}
        if extra or len({e[0] for e in eng.kept}) != len(eng.kept) or not {e[0] for e in eng.kept} <= set(pool.sess):
            bad.append(f"sessions left {extra}, kept {[e[0] for e in eng.kept]}, pool {sorted(pool.sess)}")
    else:
        for ln in eng._lane_pool or ():
            if ln.s is not None or ln.st.hist:
                bad.append("an idle lane still holds rows")
    if bad:
        bad.append(f"faults {plan}")
        bad += [x[-1500:] for x in logs if "Traceback" in x][:2]
    return bad


def schedule(seed, stops=True) -> list:
    rnd = random.Random(seed)
    base = [[rnd.randint(33, 95) for _ in range(150)] for _ in range(2)]
    ops, k = [], 0
    said = []
    for _ in range(rnd.randint(4, 14)):
        r = rnd.random()
        tail = [rnd.randint(33, 95) for _ in range(rnd.choice((1, 2, 9, 20)))]
        if said and r < 0.25:                                          # the next turn of an earlier prompt, or that prompt again
            ids = rnd.choice(said) + (tail if rnd.random() < 0.7 else [])
        elif r < 0.75:
            ids = rnd.choice(base)[:rnd.choice((20, 40, 64, 65, 100, 128, 150))] + tail
        else:
            ids = tail * rnd.choice((1, 1, 8))
        ids = ids[:MU.CTX - 45]
        said.append(ids)
        ops.append(("submit", ids, rnd.choice((1, 2, 3, 8, 17, 40)), frozenset(rnd.sample(range(3, 97), 3)) if stops and rnd.random() < 0.4 else frozenset()))
        k += 1
        ops += [("step",)] * rnd.choice((0, 0, 1, 2, 5, 12, 60))
        if rnd.random() < 0.35:
            ops += [("cancel", rnd.randrange(k))] + [("step",)] * rnd.choice((0, 1, 3))
        if rnd.random() < 0.1:
            ops.append(("exclusive",))
    return ops


FAULTS = ("CUDA out of memory. Tried to allocate 2.00 GiB", "[metal::malloc] Resource limit (499000) exceeded.", "device lost")


def with_faults(ops, seed) -> list:
    """the same schedule, a device call failing here and there"""
    rnd, out = random.Random(seed + 1), []
    for op in ops:
        out.append(op)
        if op[0] == "submit" and rnd.random() < 0.4:
            out.append(("fault", rnd.choice((1, 2, 3, 5, 9, 30)), rnd.choice(FAULTS)))
    return out


def shrink(fails, ops) -> list:
    """drop operations while `fails(ops)` stays true"""
    size = max(1, len(ops) // 2)
    while size:
        i = 0
        while i < len(ops):
            cut = ops[:i] + ops[i + size:]
            if not any(o[0] == "cancel" for o in ops[i:]) and any(o[0] == "submit" for o in ops[i:i + size]) or all(o[0] != "submit" for o in ops[i:i + size]):
                if fails(cut):
                    ops = cut
                    continue
            i += size
        size //= 2
    return ops
