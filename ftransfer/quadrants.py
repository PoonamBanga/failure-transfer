"""RQ2: cross "familiar vs unfamiliar" (from a detector's score) with "correct vs wrong".

The familiarity threshold is set on in-distribution calibration data, so that a
fixed fraction (default 5%) of in-distribution inputs count as "unfamiliar".
The two quadrants where OOD scores get it backwards:
    unfamiliar_correct: flagged as unfamiliar, but the model is right
    familiar_wrong:     looks familiar, but the model is wrong
"""
from __future__ import annotations

from typing import Dict

import numpy as np

QUADRANTS = ("familiar_correct", "familiar_wrong", "unfamiliar_correct", "unfamiliar_wrong")


def familiarity_threshold(calib_uncertainty, id_flag_rate: float = 0.05) -> float:
    return float(np.quantile(calib_uncertainty, 1.0 - id_flag_rate))


def quadrant_masks(uncertainty, correct, threshold: float) -> Dict[str, np.ndarray]:
    unfamiliar = np.asarray(uncertainty) > threshold
    correct = np.asarray(correct, dtype=bool)
    return {
        "familiar_correct": ~unfamiliar & correct,
        "familiar_wrong": ~unfamiliar & ~correct,
        "unfamiliar_correct": unfamiliar & correct,
        "unfamiliar_wrong": unfamiliar & ~correct,
    }


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    """Overlap of two boolean masks over the same images (nan if both are empty)."""
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else float("nan")
