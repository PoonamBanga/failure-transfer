"""Step 11 (CPU): two checks on the main result.

    python scripts/11_extra_checks.py --out-dir results

heldout_corruptions.csv   Does training on corrupted photos help on corruptions the detector never saw? The ten
    corruptions form four groups (noise, blur, weather, digital). For each group, D and E train without it, on
    photos that are not in the test, and are tested on the photos damaged in that way. If E does not even win here,
    our way of training on corrupted photos would be at fault.
which_scores.csv          Which scores does the detector need? D and E are trained with the 6 confidence scores only,
    with the 3 unfamiliarity scores only, and with all 9, and tested on the natural shifts.
score_weights.csv         The weight of each score in D and E with all 9 (standardised, averaged over the draws). The
    confidence scores overlap a lot, so read their weights together, not one by one.

Training is matched exactly as in 06_main_table.py.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from ftransfer.cache import MATCHED_DIR, load_scores, reference_path  # noqa: E402
from ftransfer.config import load_config  # noqa: E402
from ftransfer.data import build_dataset  # noqa: E402
from ftransfer.metrics import Ranked, failure_auroc, percentile_ci  # noqa: E402
from ftransfer.transfer import feature_matrix, make_learner, matched_draw, wrong_score  # noqa: E402

CONF = ["msp", "max_logit", "energy", "entropy", "doctor", "margin"]
OOD = ["mahalanobis", "knn", "gda"]
ALL = CONF + OOD
COLUMNS = {"conf": slice(0, 6), "ood": slice(6, 9), "all": slice(0, 9)}
GROUPS = {"noise": ["gaussian_noise", "shot_noise"], "blur": ["defocus_blur", "motion_blur"],
          "weather": ["fog", "snow", "brightness"], "digital": ["contrast", "pixelate", "jpeg_compression"]}


def bootstrap(preds, ok, n_boot, seed):
    """preds: name -> (draws, n). Failure AUROC on resamples, each with one training draw."""
    ranked = {k: [Ranked(u, ok) for u in np.atleast_2d(v)] for k, v in preds.items()}
    rng, out = np.random.RandomState(seed), {k: np.empty(n_boot) for k in preds}
    for b in range(n_boot):
        w = np.bincount(rng.randint(0, len(ok), len(ok)), minlength=len(ok)).astype(np.float64)
        for k, r in ranked.items():
            out[k][b] = r[b % len(r)].metrics(w)[0]
    return out


def compare(common, preds, ok, pairs, n_boot, seed):
    boot = bootstrap(preds, ok, n_boot, seed)
    point = {k: np.mean([failure_auroc(u, ok) for u in np.atleast_2d(v)]) for k, v in preds.items()}
    rows = [{**common, "row": k, "failure_auroc": point[k], "lo": percentile_ci(boot[k])[0], "hi": percentile_ci(boot[k])[1]} for k in preds]
    for x, y in pairs:
        lo, hi = percentile_ci(boot[x] - boot[y])
        rows.append({**common, "row": f"{x} minus {y}", "failure_auroc": point[x] - point[y], "lo": lo, "hi": hi})
    return rows


def run(m, args, corruption):
    mdir = Path(args.scores) / m
    calib, clean = load_scores(mdir / "id_calib.npz"), load_scores(mdir / "id_test.npz")
    mix = load_scores(mdir / MATCHED_DIR / "imagenet_c_mix.npz")
    if not np.array_equal(clean.paths, mix.paths):
        raise SystemExit("the corrupted photos are not the clean test photos")
    x_clean, y_clean = feature_matrix(clean, calib, ALL), ~clean.correct
    x_mix, y_mix = feature_matrix(mix, calib, ALL), ~mix.correct
    fit = lambda x, y: make_learner().fit(x, y.astype(int))  # noqa: E731

    heldout = []
    for g, (name, members) in enumerate(GROUPS.items()):
        test = np.isin(corruption, members)
        pool, preds = np.nonzero(~test)[0], {"D": [], "E": []}
        for d in range(args.draws):
            c, k, _, _ = matched_draw(np.random.RandomState(d), y_clean, y_mix, args.photos, pool)
            preds["D"].append(wrong_score(fit(x_clean[c], y_clean[c]), x_mix[test]))
            preds["E"].append(wrong_score(fit(x_mix[k], y_mix[k]), x_mix[test]))
        preds = {"MSP": mix.scores["msp"][test], **{k: np.stack(v) for k, v in preds.items()}}
        heldout += compare({"model": m, "never_seen": name, "photos": int(test.sum())}, preds, ~y_mix[test],
                           [("D", "MSP"), ("E", "D")], args.bootstrap, g)

    shifts = {n: (load_scores(mdir / f"{n}.npz"), load_scores(reference_path(mdir, n, "calib"))) for n in args.shifts}
    x_nat = {n: feature_matrix(s, ref, ALL) for n, (s, ref) in shifts.items()}
    preds, weights = {n: {} for n in shifts}, {"D": [], "E": []}
    for d in range(args.draws):
        c, k, _, _ = matched_draw(np.random.RandomState(d), y_clean, y_mix, args.photos)
        for cols, sl in COLUMNS.items():
            for row, model in (("D", fit(x_clean[c][:, sl], y_clean[c])), ("E", fit(x_mix[k][:, sl], y_mix[k]))):
                for n in shifts:
                    preds[n].setdefault(f"{row}_{cols}", []).append(wrong_score(model, x_nat[n][:, sl]))
                if cols == "all":
                    weights[row].append(model[-1].coef_[0])
    which = []
    for j, n in enumerate(shifts):
        which += compare({"model": m, "heldout": n}, {k: np.stack(v) for k, v in preds[n].items()}, shifts[n][0].correct,
                         [("D_all", "D_conf"), ("E_all", "E_conf"), ("E_conf", "D_conf"), ("E_ood", "D_ood"), ("E_all", "D_all")],
                         args.bootstrap, j)
    w = [{"model": m, "trained_on": {"D": "clean", "E": "corrupted"}[r], **dict(zip(ALL, np.mean(v, axis=0)))} for r, v in weights.items()]
    return heldout, which, w


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/experiment.json")
    p.add_argument("--scores", default="scores")
    p.add_argument("--models", nargs="*")
    p.add_argument("--shifts", nargs="*", default=["imagenet_r", "imagenet_sketch", "imagenet_v2"])
    p.add_argument("--photos", type=int, default=12500)
    p.add_argument("--draws", type=int, default=20)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()
    models = args.models or sorted(d.name for d in Path(args.scores).iterdir() if (d / "id_calib.npz").exists())
    mix, _ = build_dataset("imagenet_c_mix", load_config(args.config))
    if not np.array_equal(mix.paths, load_scores(Path(args.scores) / models[0] / MATCHED_DIR / "imagenet_c_mix.npz").paths):
        raise SystemExit("the saved scores of imagenet_c_mix were made with other photos")
    done = Parallel(n_jobs=min(4, len(models)))(delayed(run)(m, args, np.array(mix.corruption)) for m in models)
    for i, name in enumerate(("heldout_corruptions", "which_scores", "score_weights")):
        rows = [r for part in done for r in part[i]]
        out = Path(args.out_dir) / f"{name}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
