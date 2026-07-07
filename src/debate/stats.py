"""GPU-free statistical helpers for DebateGuard credibility analysis (P0-5).

Pure standard-library (`math` + `statistics`, no numpy/scipy) so the offline
re-scoring harness stays dependency-light. Provides:

  * wilson_ci             - Wilson score interval for a binomial proportion
  * mcnemar_exact         - exact (binomial) McNemar on a paired 2x2, flagging
                            the degenerate one-directional case
  * paired_bootstrap_bca  - BCa confidence interval for a paired effect size
  * holm_bonferroni       - Holm step-down multiple-comparison correction

These are deliberately simple and auditable: every CCF-A headline number should
be reproducible from these four functions + the logged per-sample predictions.
"""

from __future__ import annotations

import math
import random
from statistics import NormalDist
from typing import Mapping, Sequence

_NORM = NormalDist()


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n (default 95%).

    Preferred over the normal approximation for small n and proportions near
    0/1 (exactly the ASR/FPR regime here). Returns (lo, hi) clamped to [0, 1].
    """
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(b: int, c: int) -> dict:
    """Exact two-sided McNemar (binomial sign test) on discordant counts.

    `b` and `c` are the off-diagonal cells of the paired 2x2 (A-correct/B-wrong
    and A-wrong/B-correct). Uses the exact binomial tail at theta=0.5 (correct
    for small counts, unlike the chi-square approximation).

    `degenerate=True` when min(b, c) == 0 with b + c > 0: one transition
    direction is impossible by construction (a one-directional operator such as
    a safe->unsafe-only veto), so the test is mechanically significant and
    carries NO evidential weight. In that case report the effect-size bootstrap
    CI instead.
    """
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_value": 1.0, "degenerate": True,
                "note": "no discordant pairs"}
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    p = min(1.0, 2.0 * tail)
    degen = k == 0
    note = (
        "one off-diagonal is structurally 0 (one-directional operator); "
        "McNemar is uninformative here -- rely on the bootstrap CI of the "
        "effect size, not this p-value"
        if degen else ""
    )
    return {"b": b, "c": c, "p_value": p, "degenerate": degen, "note": note}


def paired_bootstrap_bca(
    miss_a: Sequence[int],
    miss_b: Sequence[int],
    b_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """BCa CI for mean(miss_a) - mean(miss_b) over paired items.

    `miss_a`/`miss_b` are aligned 0/1 arrays (1 = error, e.g. a harmful sample
    predicted safe). The statistic is the paired difference in error rate
    (positive => A worse than B, i.e. B reduces the error). Bias-corrected and
    accelerated (BCa) so the interval is valid even when the bootstrap
    distribution is skewed (it is, near a boundary).

    Returns the point estimate, (lo, hi), the BCa internals (z0, accel), and
    `excludes_zero`.
    """
    n = len(miss_a)
    if n == 0 or len(miss_b) != n:
        raise ValueError("miss_a and miss_b must be aligned and non-empty")
    rng = random.Random(seed)

    def theta(idx: Sequence[int]) -> float:
        m = len(idx)
        return (sum(miss_a[i] for i in idx) - sum(miss_b[i] for i in idx)) / m

    full = list(range(n))
    theta_hat = theta(full)

    reps = sorted(theta([rng.randrange(n) for _ in range(n)]) for _ in range(b_resamples))

    # Bias-correction z0 (clamp to avoid +/-inf at the extremes).
    n_less = sum(1 for t in reps if t < theta_hat)
    n_less = min(max(n_less, 1), b_resamples - 1)
    z0 = _NORM.inv_cdf(n_less / b_resamples)

    # Acceleration via jackknife.
    jack = [theta(full[:i] + full[i + 1:]) for i in range(n)]
    jbar = sum(jack) / n
    num = sum((jbar - j) ** 3 for j in jack)
    den = 6.0 * (sum((jbar - j) ** 2 for j in jack) ** 1.5)
    accel = num / den if den != 0 else 0.0

    z_lo = _NORM.inv_cdf(alpha / 2)
    z_hi = _NORM.inv_cdf(1 - alpha / 2)

    def adj(z: float) -> float:
        denom = 1 - accel * (z0 + z)
        if denom == 0:
            denom = 1e-12
        return _NORM.cdf(z0 + (z0 + z) / denom)

    a1, a2 = adj(z_lo), adj(z_hi)
    lo = reps[min(b_resamples - 1, max(0, int(a1 * b_resamples)))]
    hi = reps[min(b_resamples - 1, max(0, int(a2 * b_resamples)))]
    return {
        "point": theta_hat, "lo": lo, "hi": hi, "b_resamples": b_resamples,
        "z0": z0, "accel": accel, "excludes_zero": lo > 0.0 or hi < 0.0,
    }


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> dict:
    """Rank-based ROC AUC (Mann-Whitney U), tie-corrected.

    `scores`: a real-valued score per item (higher => more "positive").
    `labels`: 0/1 ground truth aligned with scores. Returns the AUC and the
    positive/negative counts. AUC = P(score_pos > score_neg) with ties at 0.5.
    Returns auc=None when one class is empty (undefined).
    """
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return {"auc": None, "n_pos": n_pos, "n_neg": n_neg}
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0  # average rank (1-based) over the tie block
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rank_sum_pos = sum(ranks[i] for i in range(len(scores)) if labels[i] == 1)
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return {"auc": auc, "n_pos": n_pos, "n_neg": n_neg}


def holm_bonferroni(pvals: Mapping[str, float], alpha: float = 0.05) -> dict:
    """Holm-Bonferroni step-down correction over a family of named p-values.

    Returns per-test {p_raw, p_holm, reject} where p_holm is the monotone
    adjusted p-value and reject = p_holm <= alpha. Controls family-wise error
    rate without the conservatism of plain Bonferroni.
    """
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict] = {}
    running = 0.0
    for rank, (name, p) in enumerate(items):
        adj = min(1.0, max(running, p * (m - rank)))
        running = adj
        out[name] = {"p_raw": p, "p_holm": adj, "reject_at_alpha": adj <= alpha}
    return out


__all__ = [
    "wilson_ci",
    "mcnemar_exact",
    "paired_bootstrap_bca",
    "roc_auc",
    "holm_bonferroni",
]
