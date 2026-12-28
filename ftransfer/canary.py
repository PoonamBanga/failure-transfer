"""CANARY (arXiv 2610.33063, Eqs. 1-3), adapted to our small fitting set.

What the paper does, on a frozen classifier and clean data only:
    1. PCA on the features of correctly classified training images; keep the residual outside the top K directions
    2. distance from an image's residual to its k-th nearest one among the training images of the PREDICTED class
    3. turn that distance and MSP into percentiles (s_r, s_m) of the correctly classified validation images
    4. S = w ln(s_m) + (1 - w) ln(s_r), higher = more likely right, with w tuned on clean validation images

What we had to change or fill in:
    - k = 100 needs more than 100 correct images per class; we have at most 20 (or 100), so k is chosen on the clean calib
      images, the same rule as for our kNN score. A class with fewer than k images uses its farthest one.
    - The paper does not say what happens when a percentile is 0 (ln 0). We use (1 + count) / (1 + n).
    - The paper does not give the grid for w or say how the final w is set. We take the best of 0, 0.05, ..., 1 on all calib images.
There was no official code to check against when this was written (December 2026).
"""
from __future__ import annotations

import numpy as np

from .metrics import failure_auroc

K_CANDIDATES = (1, 2, 5, 10, 20, 50)
WEIGHTS = np.linspace(0, 1, 21)
NO_IMAGES = 1e12  # distance to a class with no correct image to compare with: larger than any real one


def basis_size(n_features: int) -> int:
    """The paper's rule: 512 directions, but always leave a residual of at least 128 dimensions."""
    return max(min(512, n_features - 128), 0)


def percentile(reference, values) -> np.ndarray:
    """Share of `reference` at or below each value, never exactly 0."""
    ref = np.sort(np.asarray(reference, dtype=np.float64))
    return (1.0 + np.searchsorted(ref, values, side="right")) / (1.0 + len(ref))


class Canary:
    def fit(self, features, labels, pred, k: int = 1, n_directions=None):
        """`pred` are the model's own answers; only images it got right are used."""
        ok = np.asarray(pred) == np.asarray(labels)
        x = np.asarray(features, dtype=np.float64)[ok]
        self.mean_ = x.mean(axis=0)
        self.n_directions_ = basis_size(x.shape[1]) if n_directions is None else n_directions
        _, vecs = np.linalg.eigh(np.cov(x - self.mean_, rowvar=False))       # ascending eigenvalues
        self.residual_basis_ = vecs[:, : x.shape[1] - self.n_directions_]    # distances are the same as in the full space
        labels = np.asarray(labels)[ok]
        r = self._residual(x)
        self.bank_ = {int(c): r[labels == c] for c in np.unique(labels)}
        self.k, self.w = k, 0.5
        return self

    def _residual(self, features) -> np.ndarray:
        return ((np.asarray(features, dtype=np.float64) - self.mean_) @ self.residual_basis_).astype(np.float32)

    def distances(self, features, pred, ks) -> dict:
        """{k: distance to the k-th nearest residual of the predicted class}. A class with no images gives NO_IMAGES."""
        r, pred = self._residual(features), np.asarray(pred)
        out = {k: np.full(len(r), NO_IMAGES) for k in ks}
        for c in np.unique(pred):
            bank = self.bank_.get(int(c))
            if bank is None:
                continue
            idx = np.nonzero(pred == c)[0]
            d2 = (r[idx] ** 2).sum(1)[:, None] + (bank ** 2).sum(1)[None] - 2.0 * r[idx] @ bank.T
            d = np.sqrt(np.maximum(np.sort(d2, axis=1), 0.0))
            for k in ks:
                out[k][idx] = d[:, min(k, len(bank)) - 1]
        return out

    def distance(self, features, pred) -> np.ndarray:
        return self.distances(features, pred, [self.k])[self.k]

    def tune(self, features, pred, msp_uncertainty, correct):
        """Choose k (by the distance alone), then w, on clean calib images."""
        correct = np.asarray(correct, dtype=bool)
        d = self.distances(features, pred, K_CANDIDATES)
        self.k_auroc_ = {k: failure_auroc(v, correct) for k, v in d.items()}
        self.k = max(self.k_auroc_, key=self.k_auroc_.get)
        parts = self._log_percentiles(msp_uncertainty, d[self.k], msp_uncertainty[correct], d[self.k][correct])
        self.w_auroc_ = {float(w): failure_auroc(self._mix(parts, w), correct) for w in WEIGHTS}
        self.w = max(self.w_auroc_, key=self.w_auroc_.get)
        return self

    @staticmethod
    def _log_percentiles(msp_u, dist, ref_msp_u, ref_dist):
        """ln s_m and ln s_r: high when the image is as confident / as typical as correct clean images."""
        return np.log(percentile(-ref_msp_u, -msp_u)), np.log(percentile(-ref_dist, -dist))

    @staticmethod
    def _mix(parts, w) -> np.ndarray:
        return -(w * parts[0] + (1.0 - w) * parts[1])  # minus: higher = more likely wrong

    def score(self, msp_uncertainty, distance, ref_msp_uncertainty, ref_distance) -> np.ndarray:
        """Higher = more likely wrong. The reference is correctly classified clean calib images."""
        return self._mix(self._log_percentiles(msp_uncertainty, distance, ref_msp_uncertainty, ref_distance), self.w)
