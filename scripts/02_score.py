"""Step 2 (CPU): fit feature-based detectors on in-distribution data, then score every
dataset and label each prediction correct/incorrect.

    python scripts/02_score.py --config configs/experiment.json --family imagenet

In-distribution data is split three ways (stratified by class):
    fit    fits Mahalanobis / kNN / GDA (never scored: those scores would be in-sample)
    calib  sets thresholds and score normalisation (no shift labels needed)
    test   the in-distribution evaluation set
For CIFAR-10, `fit` is the CIFAR-10 training set and the test set is split into calib/test.
Writes scores/<model>/{id_calib,id_test,<shift>}.npz, plus scores/<model>/ref/<shift>__{calib,test}.npz
for a shift that covers only some classes (ImageNet-R: 200). That reference holds the ID images of
those classes, scored with the model choosing among the same classes, so the shift's scores can be
compared with in-distribution scores on the same scale (normalisation, thresholds, OOD AUROC).
Every score file also gets the SIRC scores, with SIRC's a and b set on the matching calib scores.

kNN's k: "knn_k": "auto" picks k from "knn_k_candidates" by failure AUROC on the in-distribution
*calib* split (no shift data involved). A fixed k larger than the number of fitting images per
class makes the k-th neighbour always another class, so the score measures how crowded a class
region is, not unfamiliarity (k=50 with 20 images per class ranked errors below correct answers).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ftransfer.cache import MATCHED_DIR, REF_DIR, load_cache, load_scores, save_scores  # noqa: E402
from ftransfer.config import family_datasets, load_config  # noqa: E402
from ftransfer.data import stratified_splits  # noqa: E402
from ftransfer.detectors import KNNDetector, build_feature_detectors  # noqa: E402
from ftransfer.metrics import failure_auroc  # noqa: E402
from ftransfer.scoring import add_sirc, restrict_to_classes, score_cache  # noqa: E402


def first_per_class(labels, n):
    """Indices of the first n images of each class, in dataset order."""
    return np.sort(np.concatenate([np.nonzero(labels == c)[0][:n] for c in np.unique(labels)]))


def choose_knn_k(fit, calib, candidates):
    """Pick k by failure AUROC on the ID calib split. Returns (k, {k: auroc})."""
    correct = calib.logits.argmax(1) == calib.labels
    feats = fit.features.astype(np.float32)
    res = {int(k): failure_auroc(KNNDetector(k=int(k)).fit(feats).score(calib.features), correct)
           for k in candidates if int(k) <= len(feats)}
    return max(res, key=res.get), res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--family", required=True)
    p.add_argument("--models", nargs="*")
    p.add_argument("--cache", default="cache")
    p.add_argument("--out", default="scores")
    p.add_argument("--fit-dataset", help="fit the feature detectors on this cached dataset (e.g. imagenet_train100) "
                   "instead of the family's default; calib and test splits stay the same")
    p.add_argument("--fit-per-class", type=int, default=0, help="use only the first N fitting images of each class "
                   "(to compare fitting-set sizes from the same source)")
    p.add_argument("--shifts", nargs="*", help="score only these shifts and leave the other score files alone")
    args = p.parse_args()

    cfg = load_config(args.config)
    fam = cfg["families"][args.family]
    shifts = args.shifts or family_datasets(cfg, args.family, role="shift")

    for m in args.models or fam["models"]:
        cdir = Path(args.cache) / m
        id_cache = load_cache(cdir / f"{fam['id']}.npz")
        splits = stratified_splits(id_cache.labels, fam["split_sizes"], fam.get("split_seed", 0))
        fit_name = args.fit_dataset or fam.get("fit")
        fit = load_cache(cdir / f"{fit_name}.npz") if fit_name else id_cache.subset(splits["fit"])
        if args.fit_per_class:
            fit = fit.subset(first_per_class(fit.labels, args.fit_per_class))
        num_classes = id_cache.logits.shape[1]

        calib_cache = id_cache.subset(splits["calib"])
        knn_k = fam.get("knn_k", 50)
        if knn_k == "auto":
            knn_k, res = choose_knn_k(fit, calib_cache, fam.get("knn_k_candidates", [1, 2, 5, 10, 20, 50]))
            print(f"[{m}] kNN k chosen on calib: {knn_k}  (calib failure AUROC by k: "
                  + ", ".join(f"{k}={v:.3f}" for k, v in res.items()) + ")")
        detectors = build_feature_detectors(fam.get("gda_covariance", "tied"), knn_k)
        for name, det in detectors.items():
            det.fit(fit.features.astype(np.float32), fit.labels, classes=np.arange(num_classes))
            print(f"[{m}] fitted {name} on {len(fit.labels)} images")
        gda_jitter = detectors["gda"].g.jitter_

        test_cache = id_cache.subset(splits["test"])
        targets = {"id_calib": calib_cache, "id_test": test_cache}
        for s in shifts:
            path = cdir / f"{s}.npz"
            if path.exists():
                targets[s] = load_cache(path)
            else:
                print(f"[{m}] skipping {s}: no cache file")

        matched = [s for s in family_datasets(cfg, args.family, role="matched") if (cdir / f"{s}.npz").exists()]

        def meta_for(name):
            entry = cfg["datasets"].get(name, {"kind": "id", "group": name})
            return {"model": m, "dataset": name, "family": args.family, "kind": entry.get("kind", "id"),
                    "group": entry.get("group", name), "role": "shift" if name in shifts else name,
                    "gda_jitter": gda_jitter, "n_fit": int(len(fit.labels)), "knn_k": int(knn_k),
                    "residual_dim": int(detectors["residual"].dim_),
                    "fit_source": fit_name or "id_split_fit"}

        calib_scores = score_cache(calib_cache, detectors, meta_for("id_calib"))
        if args.shifts:  # the clean scores and the matched set stay as they are, so they must still be the same
            saved = load_scores(Path(args.out) / m / "id_calib.npz")
            if not all(np.allclose(v, saved.scores[k], rtol=1e-4) for k, v in calib_scores.scores.items()):
                raise SystemExit(f"[{m}] the saved clean scores were made differently: score everything again without --shifts")
            targets, matched = {k: v for k, v in targets.items() if k in shifts}, []
        for name, c in targets.items():
            s = calib_scores if name == "id_calib" else score_cache(c, detectors, meta_for(name))
            ref = calib_scores
            if name in shifts and c.class_subset is not None:
                ref = score_cache(restrict_to_classes(calib_cache, c.class_subset), detectors,
                                  {**meta_for("id_calib"), "reference_for": name})
                ref_test = score_cache(restrict_to_classes(test_cache, c.class_subset), detectors,
                                       {**meta_for("id_test"), "reference_for": name})
                add_sirc(ref, ref)
                add_sirc(ref_test, ref)
                save_scores(Path(args.out) / m / REF_DIR / f"{name}__calib.npz", ref)
                save_scores(Path(args.out) / m / REF_DIR / f"{name}__test.npz", ref_test)
                print(f"[{m}] {name}: matched ID reference with {len(c.class_subset)} classes "
                      f"(calib n={len(ref)}, test n={len(ref_test)})")
            add_sirc(s, ref)
            save_scores(Path(args.out) / m / f"{name}.npz", s)
            print(f"[{m}] {name}: n={len(s)}, accuracy={s.correct.mean():.4f}")
        for name in matched:
            s = score_cache(load_cache(cdir / f"{name}.npz"), detectors, meta_for(name))
            save_scores(Path(args.out) / m / MATCHED_DIR / f"{name}.npz", s)
            print(f"[{m}] {name} (matched to id_test): n={len(s)}, accuracy={s.correct.mean():.4f}")


if __name__ == "__main__":
    main()
