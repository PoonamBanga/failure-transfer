"""Step 19 (CPU): does the help from corrupted photos on ImageNet-R come from drawings? (JOURNAL.md, section 27, check A)

    python scripts/19_imagenet_r_by_type.py

ImageNet-R names each file after its type of picture (toy_12.jpg). Corrupted minus clean training (E minus D, failure
AUROC) and the accuracy drop on two groups of types: photos of objects, and drawn or painted pictures. Same detectors and
resampling as scripts/10_gain_split.py; nothing is trained again. The drop is against the clean test photos of the same
200 classes. The type is a search tag from the dataset's collection, not a checked label.

Writes results/imagenet_r_by_type.csv. p_holm only for the 7 models x 2 groups of the rule. The other rows (each type,
averages over models) are outside it. The averages have no p-value, and "clean_accuracy" etc. are averages as well.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from ftransfer.cache import load_scores, reference_path  # noqa: E402
from ftransfer.metrics import bootstrap_p, holm, paired_gain, percentile_ci  # noqa: E402
from ftransfer.rules import RESNETS  # noqa: E402

OBJECTS = ["toy", "sculpture", "origami"]
DRAWN = ["art", "cartoon", "deviantart", "graffiti", "graphic", "painting", "sketch", "sticker", "tattoo"]
UNCLEAR = ["misc", "videogame", "embroidery"]
GROUPS = {"objects": OBJECTS, "drawn": DRAWN, **{t: [t] for t in OBJECTS + DRAWN + UNCLEAR}}
RULE = ("objects", "drawn")
MARGIN = 0.01


def picture_type(path) -> str:
    return Path(str(path)).name.split("_")[0]


def run(model: str, group: str, seed: int):
    z = np.load(ROOT / "scores_detectors" / model / "imagenet_r.npz")
    keep = np.isin([picture_type(p) for p in z["paths"]], GROUPS[group])
    ok = z["correct"].astype(bool)[keep]
    ref = load_scores(reference_path(ROOT / "scores" / model, "imagenet_r", "test")).correct
    gain, boot = paired_gain(z["E_corrupted_all"][:, keep], z["D_clean_all"][:, keep], ok, seed=seed)
    return {"model": model, "group": group, "in_rule": "yes" if group in RULE else "no", "photos": len(ok), "wrong": int((~ok).sum()),
            "clean_accuracy": float(ref.mean()), "accuracy": float(ok.mean()), "drop_points": float(100 * (ref.mean() - ok.mean())),
            "gain": gain}, boot


def finish(row, boot, p=True):
    lo, hi = percentile_ci(boot)
    return {**row, "lo": lo, "hi": hi, "p": bootstrap_p(boot) if p else "", "p_holm": "",
            "small": "yes" if max(abs(lo), abs(hi)) < MARGIN else "no"}


def main() -> None:
    models = sorted(d.name for d in (ROOT / "scores_detectors").iterdir() if d.is_dir())
    types = {picture_type(p) for p in np.load(ROOT / "scores_detectors" / models[0] / "imagenet_r.npz")["paths"]}
    assert types == set(OBJECTS + DRAWN + UNCLEAR), types
    jobs = [(m, g, j) for j, g in enumerate(GROUPS) for m in models]  # same resamples for every model
    done = dict(zip([(m, g) for m, g, _ in jobs], Parallel(5)(delayed(run)(*j) for j in jobs)))
    rows = []
    for g in GROUPS:
        rows += [finish(*done[m, g]) for m in models]
        for name, members in (("average, five ResNets", RESNETS), ("average, seven models", models)):
            mine = [done[m, g] for m in members]
            avg = {k: float(np.mean([r[k] for r, _ in mine])) if isinstance(v, float) else v for k, v in mine[0][0].items()}
            rows.append(finish({**avg, "model": name, "wrong": ""}, np.mean([b for _, b in mine], axis=0), p=False))
    family = [r for r in rows if r["group"] in RULE and r["p"] != ""]
    assert len(family) == 14
    for r, q in zip(family, holm([r["p"] for r in family])):
        r["p_holm"] = q
    for r in rows:
        q = "" if r["p_holm"] == "" else f" p_holm={r['p_holm']:.4f}"
        print(f"{r['group']:11s} {r['model']:22s} n={r['photos']:5d} drop {r['drop_points']:5.1f}  {r['gain']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]{q}")
    with open(ROOT / "results" / "imagenet_r_by_type.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
