"""YaRN ramp (low, span) written once, pure python: ramp = clip((i - low) / span, 0, 1) over i < dim / 2."""
import math


def yarn_ramp(dim, base, beta_fast, beta_slow, orig):
    cd = lambda r: dim * math.log(orig / (r * 2 * math.pi)) / (2 * math.log(base))
    low = max(math.floor(cd(beta_fast)), 0)
    return low, max(min(math.ceil(cd(beta_slow)), dim - 1) - low, 1e-3)
