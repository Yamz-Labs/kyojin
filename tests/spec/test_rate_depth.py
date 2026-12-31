"""spec.adapt.RateDepth = the MLX engine's former inline depth gate (_serve_spec g_S / g_F closure), decision for decision."""
import random

from kyojin_core.spec.adapt import RateDepth


def inline_gate(depth):
    """the closure mlx_batch.Wave.lone_arm / lone_round ran before RateDepth (kept here as the oracle)"""
    st = dict(S=1.5, F=0.5, cur=depth, rnd=0)

    def nxt():
        st["rnd"] += 1
        a = st["S"] / (st["S"] + st["F"])

        def rate(dk):
            if dk == 0:
                return 1.0
            return (1.0 + sum(a ** k for k in range(1, dk + 1))) / (1.25 + 0.14 * dk)
        best = max(range(depth + 1), key=rate)
        if best != st["cur"] and rate(best) > rate(st["cur"]) * 1.05:
            st["cur"] = best
        dk = st["cur"]
        if st["rnd"] % 16 == 0 and dk < min(depth, 3):
            dk = min(depth, 3)
        return dk

    def upd(n_acc, n_d):
        if n_d > 0:
            st["S"] = 0.8 * st["S"] + n_acc
            st["F"] = 0.8 * st["F"] + (1.0 if n_acc < n_d else 0.0)
    return nxt, upd


def test_rate_depth_matches_the_inline_gate():
    rng = random.Random(0)
    for depth in (1, 2, 3, 4, 6, 8):
        for p in (0.05, 0.3, 0.6, 0.9):
            nxt, upd = inline_gate(depth)
            g = RateDepth(depth)
            for _ in range(300):
                d = nxt()
                assert g.next_depth() == d
                drafted = min(d, rng.randint(0, int(d))) if rng.random() < 0.2 else d          # a drafter may return fewer drafts
                acc = 0
                while acc < drafted and rng.random() < p:
                    acc += 1
                upd(acc, drafted)
                g.update(acc, drafted)


def test_rate_depth_backs_off_and_probes():
    g = RateDepth(4)
    for _ in range(40):
        d = g.next_depth()
        g.update(0, d)
    seen = [g.next_depth() for _ in range(32)]
    assert 0 in seen and 3 in seen                     # off on rejected prose, a depth-3 probe every 16 rounds
    assert g.next_depth(room=1) <= 1
