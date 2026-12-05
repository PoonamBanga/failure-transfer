"""Metrics. `uncertainty`: higher = more likely wrong. `correct`: boolean array.

Failure detection treats *errors* as the positive class.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import roc_auc_score


def failure_auroc(uncertainty, correct) -> float:
    """AUROC for separating wrong (positive) from correct predictions."""
    errors = ~np.asarray(correct, dtype=bool)
    if errors.all() or not errors.any():
        return float("nan")
    return float(roc_auc_score(errors, uncertainty))


def fpr_at_95_tpr(uncertainty, correct) -> float:
    """Fraction of correct predictions flagged when the threshold catches at least 95% of errors."""
    u = np.asarray(uncertainty)
    c = np.asarray(correct, dtype=bool)
    if c.all() or not c.any():
        return float("nan")
    err_scores = np.sort(u[~c])
    threshold = err_scores[int(np.floor(0.05 * len(err_scores)))]
    return float((u[c] >= threshold).mean())


def _risk_coverage(uncertainty, correct):
    """Coverage and cumulative error counts at each distinct threshold, accepting the most
    confident inputs first. Tied scores are accepted together, so ties never get an
    arbitrary order."""
    u = np.asarray(uncertainty, dtype=np.float64)
    err = (~np.asarray(correct, dtype=bool)).astype(np.float64)
    order = np.argsort(u, kind="stable")
    u, err = u[order], err[order]
    n = len(u)
    group_ends = np.r_[np.nonzero(np.diff(u))[0], n - 1]
    cum_n = group_ends + 1.0
    cum_err = np.cumsum(err)[group_ends]
    coverage = cum_n / n
    d_coverage = np.diff(np.r_[0.0, coverage])
    return n, cum_n, cum_err, d_coverage


def aurc(uncertainty, correct) -> float:
    """Area under the risk-coverage curve (Geifman et al., 2019). Lower is better."""
    _, cum_n, cum_err, d_cov = _risk_coverage(uncertainty, correct)
    return float((d_cov * cum_err / cum_n).sum())


def optimal_aurc(correct) -> float:
    """AURC of a perfect ranking (every error after every correct prediction, no ties)."""
    c = np.asarray(correct, dtype=bool)
    n, n_err = len(c), int((~c).sum())
    err_sorted = np.r_[np.zeros(n - n_err), np.ones(n_err)]
    return float(np.mean(np.cumsum(err_sorted) / np.arange(1, n + 1)))


def e_aurc(uncertainty, correct) -> float:
    """Excess AURC: AURC minus the best possible AURC for this error rate."""
    return aurc(uncertainty, correct) - optimal_aurc(correct)


def augrc(uncertainty, correct) -> float:
    """Area under the generalised risk-coverage curve (Traub et al., 2024): the risk is
    P(accepted and wrong), so AUGRC is less dominated by the error rate than AURC.
    Lower is better."""
    n, _, cum_err, d_cov = _risk_coverage(uncertainty, correct)
    return float((d_cov * cum_err / n).sum())


def ood_auroc(uncertainty_id, uncertainty_shift) -> float:
    """Standard OOD AUROC: shifted inputs (positive) vs in-distribution inputs."""
    y = np.r_[np.zeros(len(uncertainty_id)), np.ones(len(uncertainty_shift))]
    return float(roc_auc_score(y, np.r_[uncertainty_id, uncertainty_shift]))


def bootstrap_ci(metric: Callable, uncertainty, correct, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap confidence interval for any metric(uncertainty, correct)."""
    rng = np.random.RandomState(seed)
    u, c = np.asarray(uncertainty), np.asarray(correct, dtype=bool)
    vals = []
    for _ in range(n_boot):
        idx = rng.randint(0, len(u), len(u))
        vals.append(metric(u[idx], c[idx]))
    vals = np.asarray(vals)
    vals = vals[np.isfinite(vals)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


FAILURE_METRICS = {
    "failure_auroc": failure_auroc,
    "aurc": aurc,
    "e_aurc": e_aurc,
    "augrc": augrc,
    "fpr95": fpr_at_95_tpr,
}
