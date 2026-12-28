"""Failure / OOD detectors.

CONVENTION: every detector returns an *uncertainty* score, where higher means
"more likely wrong or unfamiliar". Keep this everywhere, so metrics never need
to know which direction a score points.

Logit-based detectors take (N, C) logits. Feature-based detectors are fitted on
in-distribution features and take (N, D) features.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import logsumexp
from scipy.special import softmax as _softmax

from .gmm import GaussianDensity


def softmax(logits, temperature: float = 1.0) -> np.ndarray:
    return _softmax(np.asarray(logits, dtype=np.float64) / temperature, axis=1)


def msp(logits) -> np.ndarray:
    """Maximum softmax probability (Hendrycks & Gimpel, 2017)."""
    return -softmax(logits).max(axis=1)


def max_logit(logits) -> np.ndarray:
    """Max logit (Hendrycks et al., 2022)."""
    return -np.asarray(logits, dtype=np.float64).max(axis=1)


def energy(logits, temperature: float = 1.0) -> np.ndarray:
    """Energy score (Liu et al., 2020): -T logsumexp(logits / T)."""
    return -temperature * logsumexp(np.asarray(logits, dtype=np.float64) / temperature, axis=1)


def predictive_entropy(logits) -> np.ndarray:
    p = softmax(logits)
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)


def doctor(logits, temperature: float = 1.0) -> np.ndarray:
    """DOCTOR D_alpha (Granese et al., NeurIPS 2021): (1 - sum p^2) / sum p^2.
    Implemented without the original's input perturbation; state this in the paper."""
    g = (softmax(logits, temperature) ** 2).sum(axis=1)
    return (1.0 - g) / g


def margin(logits) -> np.ndarray:
    """Gap between the top two softmax probabilities (an extra cheap feature, not one of the 8)."""
    p = np.sort(softmax(logits), axis=1)
    return -(p[:, -1] - p[:, -2])


def temperature_msp(logits, temperature: float) -> np.ndarray:
    """MSP after dividing the logits by a temperature (Guo et al., 2017)."""
    return -softmax(logits, temperature).max(axis=1)


def maxlogit_pnorm(logits, p: float) -> np.ndarray:
    """MaxLogit-pNorm (Cattelan & Silva, UAI 2024): the largest logit after centring the logits
    and dividing them by their p-norm."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.mean(axis=1, keepdims=True)
    return -z.max(axis=1) / np.maximum((np.abs(z) ** p).sum(axis=1) ** (1.0 / p), 1e-12)


LOGIT_DETECTORS = {
    "msp": msp,
    "max_logit": max_logit,
    "energy": energy,
    "entropy": predictive_entropy,
    "doctor": doctor,
    "margin": margin,
}


class MahalanobisDetector:
    """Lee et al. (NeurIPS 2018): minimum class-conditional Mahalanobis distance with a
    shared covariance. Penultimate layer only, no input preprocessing or layer ensemble."""

    def fit(self, features, labels, classes=None):
        self.g = GaussianDensity("tied").fit(features, labels, classes)
        return self

    def score(self, features, class_subset: Optional[np.ndarray] = None) -> np.ndarray:
        return self.g.mahalanobis(features, class_subset).min(axis=1)


class GDADetector:
    """DDU-style feature density: negative log of a class-conditional Gaussian mixture.
    Pretrained models here have no spectral normalisation, so this is not full DDU."""

    def __init__(self, covariance: str = "tied"):
        self.covariance = covariance

    def fit(self, features, labels, classes=None):
        self.g = GaussianDensity(self.covariance).fit(features, labels, classes)
        return self

    def score(self, features, class_subset: Optional[np.ndarray] = None) -> np.ndarray:
        return -self.g.log_density(features, class_subset)


def _l2_normalise(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class KNNDetector:
    """Sun et al. (ICML 2022): Euclidean distance from the normalised feature to its
    k-th nearest normalised fitting feature. The paper uses k=1000 on all of ImageNet
    train; with a smaller fitting set, scale k down and report the value."""

    def __init__(self, k: int = 50, chunk_size: int = 2048):
        self.k = k
        self.chunk_size = chunk_size

    def fit(self, features, labels=None, classes=None):
        self.bank = _l2_normalise(features)
        if self.k > len(self.bank):
            raise ValueError(f"k={self.k} is larger than the fitting set ({len(self.bank)})")
        return self

    def score(self, features, class_subset=None) -> np.ndarray:
        q = _l2_normalise(features)
        out = np.empty(len(q))
        for start in range(0, len(q), self.chunk_size):
            sims = q[start:start + self.chunk_size] @ self.bank.T
            kth_sim = -np.partition(-sims, self.k - 1, axis=1)[:, self.k - 1]
            out[start:start + len(sims)] = np.sqrt(np.maximum(2.0 - 2.0 * kth_sim, 0.0))
        return out


class FeatureNormDetector:
    """L1 norm of the feature vector, as an uncertainty (-||z||_1): lower norm = less familiar.
    One of the two feature scores SIRC was published with (Xia & Bouganis, 2022)."""

    def fit(self, features, labels=None, classes=None):
        return self

    def score(self, features, class_subset=None) -> np.ndarray:
        return -np.abs(np.asarray(features, dtype=np.float64)).sum(axis=1)


class ResidualDetector:
    """ViM-style residual (Wang et al., CVPR 2022): the norm of the part of a feature that lies
    outside the top-D principal subspace of the fitting features. Higher = less familiar.
    ViM centres features at -pinv(W) b of the classifier; we centre at the mean of the fitting
    features, because CLIP's zero-shot head has no bias and we keep one rule for all models.
    D follows ViM: 1000 if the feature has >= 1500 dims, 512 if 768, otherwise half."""

    def __init__(self, dim: Optional[int] = None):
        self.dim = dim

    @staticmethod
    def default_dim(n_features: int) -> int:
        if n_features >= 1500:
            return 1000
        if n_features == 768:
            return 512
        return n_features // 2

    def fit(self, features, labels=None, classes=None):
        x = np.asarray(features, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        d = self.dim or self.default_dim(x.shape[1])
        cov = np.cov(x - self.mean_, rowvar=False)
        _, vecs = np.linalg.eigh(cov)                   # ascending eigenvalues
        self.residual_basis_ = vecs[:, : x.shape[1] - d]  # directions outside the top-d subspace
        self.dim_ = d
        return self

    def score(self, features, class_subset=None) -> np.ndarray:
        z = np.asarray(features, dtype=np.float64) - self.mean_
        return np.linalg.norm(z @ self.residual_basis_, axis=1)


# SIRC (Xia & Bouganis, ACCV 2022, Eq. 8): combine a softmax confidence S1 with a feature score S2
# ("higher = more in-distribution") by a fixed rule, no learning:
#     confidence = -(S1_max - S1) * (1 + exp(-b (S2 - a))),  a = mean(S2_id) - 3 std(S2_id),  b = 1 / std(S2_id)
# The feature score only matters when S2 falls into the low tail of the in-distribution scores.
# Checked against the paper (arXiv 2207.07506v3, Sec. 4) and the authors' code (Guoxoug/SIRC,
# utils/eval_utils.py: sirc, get_sirc_params). The paper's S1 are MSP (S1_max = 1) and -entropy
# (S1_max = 0); its S2 are the feature L1 norm and the ViM residual. The authors' code also has
# kNN. We add Mahalanobis. a and b come from in-distribution data, which the paper allows to be
# training or validation data; we use the calib split (for kNN with k=1 the fitting images
# would score themselves at distance 0).
# In this module's uncertainty convention: S1_max - S1 = u1 + offset (MSP: u1 = -MSP, offset 1;
# entropy: u1 = H, offset 0), and S2 = -u2.
SIRC_S1_OFFSET = {"msp": 1.0, "entropy": 0.0}
SIRC_PAIRS = {
    "sirc_msp_l1": ("msp", "feature_l1"),       # paper
    "sirc_msp_res": ("msp", "residual"),        # paper
    "sirc_ent_l1": ("entropy", "feature_l1"),   # paper
    "sirc_ent_res": ("entropy", "residual"),    # paper
    "sirc_msp_knn": ("msp", "knn"),             # authors' code
    "sirc_msp_maha": ("msp", "mahalanobis"),    # ours
}


def sirc_params(feature_uncertainty_id) -> tuple:
    """a, b of SIRC from in-distribution feature scores (given as uncertainties, so S2 = -u)."""
    s2 = -np.asarray(feature_uncertainty_id, dtype=np.float64)
    sd = max(float(s2.std()), 1e-12)
    return float(s2.mean() - 3.0 * sd), 1.0 / sd


def sirc(s1_uncertainty, feature_uncertainty, a: float, b: float, s1_offset: float = 1.0) -> np.ndarray:
    """SIRC as an uncertainty (higher = more likely wrong): -confidence of Eq. 8.
    s1_uncertainty + s1_offset = S1_max - S1 (MSP: offset 1; entropy: offset 0);
    feature_uncertainty = -S2."""
    s1_gap = np.maximum(np.asarray(s1_uncertainty, dtype=np.float64) + s1_offset, 0.0)
    s2 = -np.asarray(feature_uncertainty, dtype=np.float64)
    return s1_gap * (1.0 + np.exp(np.minimum(-b * (s2 - a), 700.0)))


def build_feature_detectors(gda_covariance: str = "tied", knn_k: int = 50) -> dict:
    return {
        "mahalanobis": MahalanobisDetector(),
        "knn": KNNDetector(k=knn_k),
        "gda": GDADetector(covariance=gda_covariance),
        "feature_l1": FeatureNormDetector(),
        "residual": ResidualDetector(),
    }
