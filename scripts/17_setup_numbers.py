"""Step 17 (CPU): the numbers in the paper's setup section, from the saved model outputs.

    python scripts/17_setup_numbers.py

results/accuracy.csv       how often each model is right on each test set. On ImageNet-R and ObjectNet the model chooses
                           among the classes of that set only.
results/matched_sets.csv   the detector's training sets, averaged over the 20 draws of 06_main_table.py: how many photos,
                           how many wrong answers, and how many photos the clean and the corrupted set have in common.
results/accuracy_drop.csv  how much lower the accuracy on each test set is than on clean photos of the same classes, in
                           points: the 25,000 clean test photos, or for ImageNet-R and ObjectNet the clean test photos of the
                           same classes, scored the same way. The last rows average the seven models. This is the check
                           written into the prediction (JOURNAL.md, section 11): at least 20 points on ObjectNet, less than
                           15 on the two new V2 sets.

Other models or test sets, for the five extra checks: --scores, --models, --shifts, --files, and --prefix for the names of
the files in results/.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ftransfer.cache import MATCHED_DIR, load_scores, reference_path  # noqa: E402
from ftransfer.transfer import matched_draw  # noqa: E402

MODELS = ["resnet50", "resnet101", "vit_b16", "resnet50_a1", "clip_b32", "resnet50_plain", "resnet101_plain"]
SETS = ["id_calib", "id_test", "imagenet_v2", "imagenet_r", "imagenet_sketch", "objectnet", "imagenet_v2_threshold", "imagenet_v2_top"]
SHIFTS = SETS[2:]
FILES = ["accuracy", "matched_sets", "accuracy_drop"]
PHOTOS, DRAWS = 12500, 20  # the defaults of 06_main_table.py


def write(name, rows):
    with open(ROOT / "results" / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(*r.values())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", default="scores")
    p.add_argument("--models", nargs="+", default=MODELS)
    p.add_argument("--shifts", nargs="+", default=SHIFTS)
    p.add_argument("--files", nargs="+", default=FILES, choices=FILES)
    p.add_argument("--prefix", default="")
    args = p.parse_args()
    accuracy, sets, drop = [], [], []
    for m in args.models:
        d = ROOT / args.scores / m
        for s in SETS[:2] + args.shifts:
            ok = load_scores(d / f"{s}.npz").correct
            accuracy.append({"model": m, "photos_from": s, "photos": len(ok), "accuracy": f"{ok.mean():.6f}"})
        for s in args.shifts:
            ok, ref = load_scores(d / f"{s}.npz").correct, load_scores(reference_path(d, s, "test")).correct
            drop.append({"model": m, "test_set": s, "clean_photos": len(ref), "clean_accuracy": f"{ref.mean():.6f}",
                         "accuracy": f"{ok.mean():.6f}", "drop_points": f"{100 * (ref.mean() - ok.mean()):.2f}"})
        clean, mix = load_scores(d / "id_test.npz"), load_scores(d / MATCHED_DIR / "imagenet_c_mix.npz")
        accuracy.append({"model": m, "photos_from": "id_test, corrupted", "photos": len(mix.correct), "accuracy": f"{mix.correct.mean():.6f}"})
        size, wrong, shared = [], [], []
        for i in range(DRAWS):
            a, b, n_wrong, n_right = matched_draw(np.random.RandomState(i), ~clean.correct, ~mix.correct, PHOTOS)
            size.append(n_wrong + n_right)
            wrong.append(n_wrong)
            shared.append(len(np.intersect1d(a, b)) / len(a))
        sets.append({"model": m, "photos": f"{np.mean(size):.2f}", "wrong": f"{np.mean(wrong):.2f}", "shared": f"{np.mean(shared):.4f}"})
    count = {2: "two", 7: "seven"}.get(len(args.models), len(args.models))
    for s in args.shifts:
        mine = [r for r in drop if r["test_set"] == s]
        drop.append({"model": f"average of the {count}", "test_set": s, "clean_photos": "",
                     "clean_accuracy": f"{np.mean([float(r['clean_accuracy']) for r in mine]):.6f}",
                     "accuracy": f"{np.mean([float(r['accuracy']) for r in mine]):.6f}",
                     "drop_points": f"{np.mean([100 * (float(r['clean_accuracy']) - float(r['accuracy'])) for r in mine]):.2f}"})
    for name, rows in zip(FILES, (accuracy, sets, drop)):
        if name in args.files:
            write(f"{args.prefix}{name}.csv", rows)


if __name__ == "__main__":
    main()
