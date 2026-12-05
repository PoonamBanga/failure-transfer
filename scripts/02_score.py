"""Step 2 (CPU): fit feature-based detectors on in-distribution data, then score every
dataset and label each prediction correct/incorrect.

    python scripts/02_score.py --config configs/experiment.json --family imagenet

In-distribution data is split three ways (stratified by class):
    fit    fits Mahalanobis / kNN / GDA (never scored: those scores would be in-sample)
    calib  sets thresholds and score normalisation (no shift labels needed)
    test   the in-distribution evaluation set
For CIFAR-10, `fit` is the CIFAR-10 training set and the test set is split into calib/test.
Writes scores/<model>/{id_calib,id_test,<shift>}.npz
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ftransfer.cache import load_cache, save_scores  # noqa: E402
from ftransfer.config import family_datasets, load_config  # noqa: E402
from ftransfer.data import stratified_splits  # noqa: E402
from ftransfer.detectors import build_feature_detectors  # noqa: E402
from ftransfer.scoring import score_cache  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--family", required=True)
    p.add_argument("--models", nargs="*")
    p.add_argument("--cache", default="cache")
    p.add_argument("--out", default="scores")
    args = p.parse_args()

    cfg = load_config(args.config)
    fam = cfg["families"][args.family]
    shifts = family_datasets(cfg, args.family, role="shift")

    for m in args.models or fam["models"]:
        cdir = Path(args.cache) / m
        id_cache = load_cache(cdir / f"{fam['id']}.npz")
        splits = stratified_splits(id_cache.labels, fam["split_sizes"], fam.get("split_seed", 0))
        fit = load_cache(cdir / f"{fam['fit']}.npz") if fam.get("fit") else id_cache.subset(splits["fit"])
        num_classes = id_cache.logits.shape[1]

        detectors = build_feature_detectors(fam.get("gda_covariance", "tied"), fam.get("knn_k", 50))
        for name, det in detectors.items():
            det.fit(fit.features.astype(np.float32), fit.labels, classes=np.arange(num_classes))
            print(f"[{m}] fitted {name} on {len(fit.labels)} images")
        gda_jitter = detectors["gda"].g.jitter_

        targets = {"id_calib": id_cache.subset(splits["calib"]), "id_test": id_cache.subset(splits["test"])}
        for s in shifts:
            path = cdir / f"{s}.npz"
            if path.exists():
                targets[s] = load_cache(path)
            else:
                print(f"[{m}] skipping {s}: no cache file")

        for name, c in targets.items():
            entry = cfg["datasets"].get(name, {"kind": "id", "group": name})
            meta = {"model": m, "dataset": name, "family": args.family, "kind": entry.get("kind", "id"),
                    "group": entry.get("group", name), "role": "shift" if name in shifts else name,
                    "gda_jitter": gda_jitter, "n_fit": int(len(fit.labels))}
            s = score_cache(c, detectors, meta)
            save_scores(Path(args.out) / m / f"{name}.npz", s)
            print(f"[{m}] {name}: n={len(s)}, accuracy={s.correct.mean():.4f}")


if __name__ == "__main__":
    main()
