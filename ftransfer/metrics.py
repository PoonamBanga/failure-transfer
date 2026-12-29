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


def _tie_groups(u):
    """Group id of each score in ascending order of value (equal scores share a group)."""
    u = np.asarray(u, dtype=np.float64)
    order = np.argsort(u, kind="stable")
    us = u[order]
    g_sorted = np.r_[0, np.cumsum(us[1:] != us[:-1])]
    gid = np.empty(len(u), dtype=np.int64)
    gid[order] = g_sorted
    return gid, int(g_sorted[-1]) + 1 if len(u) else 0


def _weighted_auroc(gid, n_groups, w_pos, w_neg) -> float:
    """AUROC (ties count one half) with per-sample weights, in O(n) given tie groups."""
    wp_tot, wn_tot = w_pos.sum(), w_neg.sum()
    if wp_tot == 0 or wn_tot == 0:
        return float("nan")
    gp = np.bincount(gid, w_pos, n_groups)
    gn = np.bincount(gid, w_neg, n_groups)
    below = np.cumsum(gn) - gn
    return float((gp * (below + 0.5 * gn)).sum() / (wp_tot * wn_tot))


def bootstrap_failure_auroc(scores: dict, correct, n_boot: int = 1000, seed: int = 0) -> dict:
    """Failure AUROC of every score in `scores` on the *same* bootstrap resamples, so differences
    between scores get paired intervals. A resample is a multinomial weight per image, so each one
    costs O(n). The resamples depend only on (len(correct), seed): separate calls with the same
    images and seed are paired too. Returns {name: array of n_boot AUROCs}."""
    err = ~np.asarray(correct, dtype=bool)
    n = len(err)
    prep = {k: _tie_groups(v) for k, v in scores.items()}
    rng = np.random.RandomState(seed)
    out = {k: np.empty(n_boot) for k in scores}
    for b in range(n_boot):
        w = np.bincount(rng.randint(0, n, n), minlength=n).astype(np.float64)
        wp, wn = w * err, w * ~err
        for k, (gid, ng) in prep.items():
            out[k][b] = _weighted_auroc(gid, ng, wp, wn)
    return out


def percentile_ci(values, alpha: float = 0.05):
    v = np.asarray(values)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def error_at_coverage(uncertainty, correct, coverage: float = 0.8) -> float:
    """Error rate among the most confident `coverage` of the inputs. Lower is better."""
    _, cum_n, cum_err, _ = _risk_coverage(uncertainty, correct)
    i = np.searchsorted(cum_n, coverage * len(correct) - 1e-9)
    return float(cum_err[i] / cum_n[i])


class Ranked:
    """A score sorted once, so that all metrics on a bootstrap resample (one weight per image) cost O(n)."""

    def __init__(self, uncertainty, correct):
        u = np.asarray(uncertainty, dtype=np.float64)
        self.order = np.argsort(u, kind="stable")
        us = u[self.order]
        self.ends = np.r_[np.nonzero(us[1:] != us[:-1])[0], len(u) - 1]
        self.err = (~np.asarray(correct, dtype=bool))[self.order].astype(np.float64)

    def metrics(self, w, coverage: float = 0.8) -> np.ndarray:
        """failure AUROC, AURC, AUGRC and error rate at `coverage`, in the order of RANKED_METRICS."""
        w = w[self.order]
        cum_n, cum_err = np.cumsum(w)[self.ends], np.cumsum(w * self.err)[self.ends]
        n, n_err = cum_n[-1], cum_err[-1]
        d_n, d_err = np.diff(cum_n, prepend=0.0), np.diff(cum_err, prepend=0.0)
        right = cum_n - cum_err
        d_right = d_n - d_err
        auroc = (d_err * (right - 0.5 * d_right)).sum() / (n_err * (n - n_err))
        i = np.searchsorted(cum_n, coverage * n - 1e-9)
        return np.array([auroc, (d_n * cum_err / np.maximum(cum_n, 1.0)).sum() / n, (d_n * cum_err).sum() / n**2,
                         cum_err[i] / cum_n[i]])


RANKED_METRICS = ("failure_auroc", "aurc", "augrc", "error_at_80")


def bootstrap_p(differences) -> float:
    """Two-sided p-value for "no difference" from bootstrap differences (never below 2 / (resamples + 1))."""
    d = np.asarray(differences)
    return float(min(1.0, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1)))


def paired_gain(x, y, correct, n_boot: int = 10000, seed: int = 0):
    """Failure AUROC of x minus that of y, both (training draws, photos), on the same photos.
    Returns (the difference averaged over the draws, its value on each bootstrap resample). As in 10_gain_split.py, every
    resample of the photos uses one training draw, and the same seed gives the same resamples for every model."""
    rx, ry = ([Ranked(u, correct) for u in np.atleast_2d(s)] for s in (x, y))
    n = len(correct)
    auroc = lambda r, w: r.metrics(w)[0]  # noqa: E731
    ones = np.ones(n)
    gain = np.mean([auroc(r, ones) for r in rx]) - np.mean([auroc(r, ones) for r in ry])
    rng, out = np.random.RandomState(seed), np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.randint(0, n, n), minlength=n).astype(np.float64)
        out[b] = auroc(rx[b % len(rx)], w) - auroc(ry[b % len(ry)], w)
    return float(gain), out


def holm(p_values) -> np.ndarray:
    """Holm's correction for testing many things at once."""
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    stepped = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty(len(p))
    out[order] = np.minimum(stepped, 1.0)
    return out


FAILURE_METRICS = {
    "failure_auroc": failure_auroc,
    "aurc": aurc,
    "e_aurc": e_aurc,
    "augrc": augrc,
    "fpr95": fpr_at_95_tpr,
}
