"""On-disk formats.

cache/<model>/<dataset>.npz   (written by 01_extract.py on GPU)
    logits (N, C) float32, features (N, D) float16, labels (N,), paths (N,) str,
    class_subset (K,) or empty, meta (JSON string)

scores/<model>/<dataset>.npz  (written by 02_score.py on CPU)
    score__<detector> (N,), correct, pred, labels, paths, meta
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np


@dataclass
class Cache:
    logits: np.ndarray
    features: np.ndarray
    labels: np.ndarray
    paths: np.ndarray
    class_subset: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)

    def subset(self, idx) -> "Cache":
        return Cache(self.logits[idx], self.features[idx], self.labels[idx], self.paths[idx],
                     self.class_subset, dict(self.meta))


def save_cache(path, logits, features, labels, paths, class_subset=None, meta=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, logits=np.asarray(logits, np.float32), features=np.asarray(features, np.float16),
             labels=np.asarray(labels, np.int64), paths=np.asarray(paths, dtype=str),
             class_subset=np.asarray([] if class_subset is None else class_subset, np.int64),
             meta=np.array(json.dumps(meta or {})))


def load_cache(path) -> Cache:
    z = np.load(path)
    subset = z["class_subset"]
    return Cache(z["logits"], z["features"], z["labels"], z["paths"],
                 subset if len(subset) else None, json.loads(str(z["meta"])))


@dataclass
class Scores:
    scores: Dict[str, np.ndarray]
    correct: np.ndarray
    pred: np.ndarray
    labels: np.ndarray
    paths: np.ndarray
    meta: dict

    def __len__(self) -> int:
        return len(self.correct)


def save_scores(path, s: Scores) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"score__{k}": v for k, v in s.scores.items()}
    np.savez(path, correct=s.correct, pred=s.pred, labels=s.labels, paths=np.asarray(s.paths, dtype=str),
             meta=np.array(json.dumps(s.meta)), **arrays)


REF_DIR = "ref"
MATCHED_DIR = "matched"


def reference_path(model_dir, dataset: str, split: str) -> Path:
    """In-distribution reference for `dataset`: scores/<model>/ref/<dataset>__<split>.npz when the
    shift needed its own (a class subset, e.g. ImageNet-R), else scores/<model>/id_<split>.npz."""
    model_dir = Path(model_dir)
    p = model_dir / REF_DIR / f"{dataset}__{split}.npz"
    return p if p.exists() else model_dir / f"id_{split}.npz"


def load_scores(path) -> Scores:
    z = np.load(path)
    scores = {k[len("score__"):]: z[k] for k in z.files if k.startswith("score__")}
    return Scores(scores, z["correct"].astype(bool), z["pred"], z["labels"], z["paths"], json.loads(str(z["meta"])))
