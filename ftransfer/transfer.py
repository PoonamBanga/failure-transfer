"""RQ3/RQ4: learned failure detectors and leave-one-shift-out transfer.

Raw detector scores are not comparable across models or datasets: a 10-class and
a 1000-class softmax produce different entropy ranges. So each score is first
standardised against the in-distribution *calibration* split of the same model,
which needs no labels from the target shift:

    z = (score - median_calib) / IQR_calib       ("robust_z", default)

The learned detector maps these standardised scores to P(prediction is wrong).
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .cache import Scores
from .metrics import failure_auroc


def robust_z(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    q25, med, q75 = np.quantile(reference, [0.25, 0.5, 0.75])
    return (scores - med) / max(q75 - q25, 1e-12)


def percentile_rank(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Fraction of calibration scores below each score. Saturates at 1 for strongly
    shifted data, which loses ranking information; robust_z does not."""
    ref = np.sort(reference)
    return np.searchsorted(ref, scores, side="right") / len(ref)


NORMALISERS = {"robust_z": robust_z, "percentile": percentile_rank}


def feature_matrix(s: Scores, calib: Scores, detectors: Sequence[str], norm: str = "robust_z") -> np.ndarray:
    f = NORMALISERS[norm]
    return np.column_stack([f(s.scores[d], calib.scores[d]) for d in detectors])


def make_learner(kind: str = "logreg", seed: int = 0):
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, random_state=seed)
    raise ValueError(kind)


def wrong_score(model, x) -> np.ndarray:
    """How likely the detector thinks each answer is wrong, as log-odds. Not predict_proba: far from the training
    data the probability rounds to exactly 1.0 for many photos, and photos with equal scores can't be ranked."""
    return model.decision_function(x)


def matched_draw(rng, wrong_clean, wrong_mix, photos: int, pool=None):
    """One training draw: `photos` photos at random (from `pool`, default all), then the clean and the corrupted
    version of the draw cut to the same number of wrong and of right answers.
    Returns (indices for clean, indices for corrupted, n_wrong, n_right)."""
    chosen = rng.choice(len(wrong_clean) if pool is None else pool, size=photos, replace=False)
    n_wrong = int(min(wrong_clean[chosen].sum(), wrong_mix[chosen].sum()))
    n_right = int(min((~wrong_clean[chosen]).sum(), (~wrong_mix[chosen]).sum()))
    cut = lambda y: np.concatenate([chosen[y[chosen]][:n_wrong], chosen[~y[chosen]][:n_right]])  # noqa: E731
    return cut(wrong_clean), cut(wrong_mix), n_wrong, n_right  # `chosen` is already in random order


def pooled_training_set(blocks: List[np.ndarray], errors: List[np.ndarray], max_per_block: int, seed: int = 0):
    """Stack training shifts, subsampling each to at most max_per_block rows so no single
    large shift dominates the learned detector."""
    rng = np.random.RandomState(seed)
    xs, ys = [], []
    for x, y in zip(blocks, errors):
        idx = rng.choice(len(x), size=min(len(x), max_per_block), replace=False)
        xs.append(x[idx])
        ys.append(y[idx])
    return np.vstack(xs), np.concatenate(ys)


def best_single_detector(train_sets: List[Scores], detectors: Sequence[str]) -> str:
    """Pick the single score with the highest mean failure AUROC over the *training* shifts.
    Never choose it using the held-out shift, or the baseline gets to cheat."""
    means = {d: np.nanmean([failure_auroc(s.scores[d], s.correct) for s in train_sets]) for d in detectors}
    return max(means, key=means.get)


def fit_and_predict(train_sets: List[Scores], train_calibs: List[Scores], test_set: Scores, test_calib: Scores,
                    detectors: Sequence[str], learner: str = "logreg", norm: str = "robust_z",
                    max_per_block: int = 5000, seed: int = 0, tag: str = None,
                    baselines: Sequence[str] = ("msp",)) -> Dict[str, np.ndarray]:
    """Train on labelled shifts, predict P(wrong) on the held-out shift. Returns uncertainty
    scores for the held-out shift: the learned detector, the single score that was best on the
    training shifts, and fixed baselines (MSP, SIRC) read straight from the test scores.
    `tag` names the score group in the method names, e.g. learned_logreg[conf]."""
    blocks = [feature_matrix(s, c, detectors, norm) for s, c in zip(train_sets, train_calibs)]
    errors = [~s.correct for s in train_sets]
    x, y = pooled_training_set(blocks, errors, max_per_block, seed)
    model = make_learner(learner, seed).fit(x, y.astype(int))
    x_test = feature_matrix(test_set, test_calib, detectors, norm)
    best = best_single_detector(train_sets, detectors)
    sfx = f"[{tag}]" if tag else ""
    out = {f"learned_{learner}{sfx}": wrong_score(model, x_test),
           f"best_single_on_train{sfx}[{best}]": test_set.scores[best]}
    for b in baselines:
        out[b] = test_set.scores[b]
    return out
