"""Descriptive statistics helpers for Phase 2 (Python standard library only).

Quantiles use linear interpolation between order statistics at index
(n - 1) * p, the same definition used by common statistical software.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence


def _values(values: Iterable[float]) -> list[float]:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError("at least one value is required")
    return vals


def mean(values: Iterable[float]) -> float:
    vals = _values(values)
    return sum(vals) / len(vals)


def sample_sd(values: Iterable[float], mu: float | None = None) -> float:
    """Sample standard deviation (n - 1 denominator). Returns 0.0 for n < 2."""
    vals = _values(values)
    n = len(vals)
    if n < 2:
        return 0.0
    center = mean(vals) if mu is None else mu
    return math.sqrt(sum((v - center) ** 2 for v in vals) / (n - 1))


def quantile(values: Iterable[float], probability: float) -> float:
    """Linear-interpolated quantile; probability is a fraction in [0, 1]."""
    vals = sorted(_values(values))
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1")
    if len(vals) == 1:
        return vals[0]
    position = (len(vals) - 1) * probability
    lower = int(math.floor(position))
    upper = min(lower + 1, len(vals) - 1)
    fraction = position - lower
    return vals[lower] + (vals[upper] - vals[lower]) * fraction


def median(values: Iterable[float]) -> float:
    return quantile(values, 0.5)


def describe(values: Iterable[float]) -> dict[str, float | int]:
    vals = _values(values)
    mu = mean(vals)
    p05 = quantile(vals, 0.05)
    p25 = quantile(vals, 0.25)
    p50 = quantile(vals, 0.50)
    p75 = quantile(vals, 0.75)
    p95 = quantile(vals, 0.95)
    return {
        "n": len(vals),
        "mean": mu,
        "sd": sample_sd(vals, mu),
        "min": min(vals),
        "p05": p05,
        "p25": p25,
        "median": p50,
        "p75": p75,
        "p95": p95,
        "max": max(vals),
        "iqr": p75 - p25,
    }


def histogram(values: Iterable[float], bins: int = 30) -> dict[str, list[float] | list[int]]:
    vals = _values(values)
    if bins < 1:
        raise ValueError("bins must be at least 1")
    lo, hi = min(vals), max(vals)
    if lo == hi:
        lo -= 0.5
        hi += 0.5
    width = (hi - lo) / bins
    counts = [0] * bins
    for value in vals:
        index = int((value - lo) / width)
        if index >= bins:
            index = bins - 1
        if index < 0:
            index = 0
        counts[index] += 1
    edges = [lo + width * i for i in range(bins)] + [hi]
    return {"bin_edges": edges, "counts": counts}


def pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Pearson correlation coefficient, or None when undefined."""
    x = [float(v) for v in xs]
    y = [float(v) for v in ys]
    if len(x) != len(y):
        raise ValueError("sequences must have equal length")
    if len(x) < 2:
        return None
    mx, my = mean(x), mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / math.sqrt(sxx * syy)


def variance_decomposition(groups: Sequence[Sequence[float]]) -> dict[str, float | int | None]:
    """One-way descriptive variance split: between-group share of total sum of squares."""
    clean = [[float(v) for v in group] for group in groups if len(group) > 0]
    all_vals = [v for group in clean for v in group]
    if not all_vals:
        raise ValueError("at least one value is required")
    grand = mean(all_vals)
    total_ss = sum((v - grand) ** 2 for v in all_vals)
    between_ss = sum(len(group) * (mean(group) - grand) ** 2 for group in clean)
    within_sds = [sample_sd(group) for group in clean if len(group) >= 2]
    group_means = [mean(group) for group in clean]
    return {
        "group_count": len(clean),
        "eta_squared": (between_ss / total_ss) if total_ss > 0 else None,
        "mean_within_group_sd": mean(within_sds) if within_sds else 0.0,
        "between_group_mean_sd": sample_sd(group_means) if len(group_means) >= 2 else 0.0,
    }


def lag1_autocorrelation(sequences: Sequence[Sequence[float]]) -> dict[str, float | int | None]:
    """Pearson correlation between adjacent values inside each sequence."""
    pairs = [
        (float(sequence[i]), float(sequence[i + 1]))
        for sequence in sequences
        for i in range(len(sequence) - 1)
    ]
    if len(pairs) < 2:
        return {"r": None, "adjacent_pairs": len(pairs)}
    return {
        "r": pearson([p[0] for p in pairs], [p[1] for p in pairs]),
        "adjacent_pairs": len(pairs),
    }
