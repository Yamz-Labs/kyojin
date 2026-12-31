"""Robust sample spread for smoke gate cells.

A cell's spread is (max - min) / median of its samples. With 5 or more samples the highest and the lowest are dropped
before taking max - min (the median still uses every sample), so one outlier caused by a short host hiccup no longer voids
a 40-minute baseline, while two or more bad samples still show up in the spread.
"""
import statistics

ROBUST_MIN_N = 5


def robust_spread(samples, spread=None):
    """Return the spread of `samples`; `spread` (the bench's own value) is returned unchanged below ROBUST_MIN_N samples."""
    vals = [float(v) for v in (samples or []) if v is not None]
    if len(vals) < ROBUST_MIN_N:
        return spread
    med = statistics.median(vals)
    if med <= 0:
        return spread
    mid = sorted(vals)[1:-1]
    return (max(mid) - min(mid)) / med
