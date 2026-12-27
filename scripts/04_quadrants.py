"""Step 4, RQ2 (CPU): familiar/unfamiliar x correct/wrong quadrants, and whether the
same images land in the problem quadrants across models.

    python scripts/04_quadrants.py --scores scores --out results/quadrants

Writes:
    counts.csv     quadrant counts per model x dataset x detector
    overlap.csv    Jaccard overlap of the problem quadrants between model pairs
                   (only meaningful where models were run on the same images, i.e. one family)
    examples.json  image paths to visualise: the most confidently wrong "familiar" images
                   and the most "unfamiliar" images the model still gets right
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ftransfer.cache import load_scores, reference_path  # noqa: E402
from ftransfer.quadrants import QUADRANTS, familiarity_threshold, jaccard, quadrant_masks  # noqa: E402

PROBLEM = ("unfamiliar_correct", "familiar_wrong")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", default="scores")
    p.add_argument("--out", default="results/quadrants")
    p.add_argument("--id-flag-rate", type=float, default=0.05)
    p.add_argument("--n-examples", type=int, default=25)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    masks = {}  # (model, dataset, detector) -> {quadrant: mask}
    paths = {}
    counts, examples = [], {}
    for mdir in sorted(d for d in Path(args.scores).iterdir() if d.is_dir()):
        for f in sorted(mdir.glob("*.npz")):
            if f.stem == "id_calib":
                continue
            s = load_scores(f)
            calib = load_scores(reference_path(mdir, f.stem, "calib"))  # matched classes for ImageNet-R
            paths[(mdir.name, f.stem)] = s.paths
            for det, u in s.scores.items():
                tau = familiarity_threshold(calib.scores[det], args.id_flag_rate)
                q = quadrant_masks(u, s.correct, tau)
                masks[(mdir.name, f.stem, det)] = q
                counts.append({"model": mdir.name, "dataset": f.stem, "kind": s.meta.get("kind"), "detector": det,
                               "threshold": tau, "n": len(s), **{k: int(v.sum()) for k, v in q.items()}})
                fw = np.nonzero(q["familiar_wrong"])[0]
                uc = np.nonzero(q["unfamiliar_correct"])[0]
                examples[f"{mdir.name}|{f.stem}|{det}"] = {
                    "familiar_wrong_most_confident": s.paths[fw[np.argsort(u[fw])][:args.n_examples]].tolist(),
                    "unfamiliar_correct_most_unfamiliar": s.paths[uc[np.argsort(-u[uc])][:args.n_examples]].tolist(),
                }

    overlap = []
    models = sorted({k[0] for k in masks})
    for (m1, m2) in itertools.combinations(models, 2):
        for (m, d, det), q1 in masks.items():
            if m != m1 or (m2, d, det) not in masks:
                continue
            if not np.array_equal(paths[(m1, d)], paths[(m2, d)]):
                continue  # different images (e.g. different families): overlap is meaningless
            q2 = masks[(m2, d, det)]
            overlap.append({"model_a": m1, "model_b": m2, "dataset": d, "detector": det,
                            **{f"jaccard_{k}": jaccard(q1[k], q2[k]) for k in PROBLEM}})

    for name, rows in [("counts.csv", counts), ("overlap.csv", overlap)]:
        if rows:
            with open(out / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    (out / "examples.json").write_text(json.dumps(examples, indent=1))
    print(f"wrote {len(counts)} count rows, {len(overlap)} overlap rows to {out}")


if __name__ == "__main__":
    main()
