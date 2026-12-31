"""Correctness bars = the reference teacher-forced gate verdict, same numbers.

The gate compares a candidate to the control on teacher-forced text: top-1 agreement (%) and mean KLD(ctl || cand) in nats.
  bar_agree = self_agree - 0.5 pt ; bar_kld = max(1.5 * self_kld, 1.5 * 1e-6)
  self floor < 1e-6 (the control is bit-exact against itself): bar_agree = min(bar_agree, 95.0), bar_kld = 8e-3
`self_*` is the reference run twice on the same prompts (the noise floor of the reference itself)."""
AGREE_MARGIN = 0.5
KLD_FACTOR = 1.5
KLD_FLOOR = 1e-6
DET_KLD = 8e-3
DET_AGREE = 95.0


def bars(self_agree_pct, self_kld):
    bar_a = self_agree_pct - AGREE_MARGIN
    bar_k = max(KLD_FACTOR * self_kld, KLD_FACTOR * KLD_FLOOR)
    if self_kld < KLD_FLOOR:
        bar_a, bar_k = min(bar_a, DET_AGREE), DET_KLD
    return bar_a, bar_k


def judge(agree_pct, kld, self_agree_pct=100.0, self_kld=0.0):
    bar_a, bar_k = bars(self_agree_pct, self_kld)
    return {"ok": agree_pct >= bar_a and kld <= bar_k, "agree_pct": agree_pct, "kld": kld,
            "bar_agree_pct": bar_a, "bar_kld": bar_k, "self_agree_pct": self_agree_pct, "self_kld": self_kld}
