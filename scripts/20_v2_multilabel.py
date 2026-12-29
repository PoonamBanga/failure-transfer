"""Step 20 (CPU): does the harm on ImageNet-V2 remain when every valid label counts? (JOURNAL.md, section 27, check B)

    python scripts/20_v2_multilabel.py

Many ImageNet-V2 photos show more than one ImageNet class. Anzaku et al. ("Leveraging Human-Machine Interactions for
Computer Vision Dataset Quality Enhancement", github.com/esla/Multilabelfy, Apache-2.0) list every valid label. Here an
answer is right if it is any of them. The photos without a valid label are left out. Detector scores stay as they are, only
right and wrong change. "original" is the usual scoring on the same photos.

Downloads the label file once, at a fixed commit, into data/imagenetv2-multilabel/ and checks its sha256.
Writes results/v2_multilabel.csv: corrupted minus clean training (E minus D, failure AUROC), same detectors and resampling as
scripts/10_gain_split.py. p_holm is over the seven models, separately for each kind of label.

--sets, --models, --scores, --detectors and --out score other test sets in the same way: the drawn versions, the RegNets, and
the two new ImageNet-V2 sets. Of the new sets, only the photos that are also in the main ImageNet-V2 set (same file name, same
class) have valid labels, and only these are used. I decided all of this after seeing the result of check B, so it is outside
every rule of section 27.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

from ftransfer.cache import load_scores  # noqa: E402
from ftransfer.metrics import bootstrap_p, holm, paired_gain, percentile_ci  # noqa: E402
from ftransfer.rules import RESNETS  # noqa: E402

COMMIT = "bdfd9648847ac7c36bee559f6edc7eed00bfdfb7"
URL = f"https://raw.githubusercontent.com/esla/Multilabelfy/{COMMIT}/assets/ImageNetV2_refined_labels/imagenetv2_refined_labels.json"
SHA256 = "1114aaef3180d0d462ffc9942026855ad0997f4e4aad91123097fed86b85d31d"
MARGIN = 0.01
NEW_VERSIONS = ("imagenet_v2_threshold", "imagenet_v2_top")


def valid_labels() -> dict:
    path = ROOT / "data" / "imagenetv2-multilabel" / "imagenetv2_refined_labels.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=60) as r:
            path.write_bytes(r.read())
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != SHA256:
        sys.exit(f"{path} is not the expected file (sha256 {found})")
    return {name: {int(c) for c in labels} for name, labels in json.loads(path.read_text()).items()}


def rescore(pred, names, valid):
    """(is the answer any valid label?, does the photo have a valid label?)"""
    listed = [valid.get(n, set()) for n in names]
    return np.array([int(p) in v for p, v in zip(pred, listed)]), np.array([bool(v) for v in listed])


def run(model: str, valid: dict, dataset: str = "imagenet_v2", scores: str = "scores", detectors: str = "scores_detectors"):
    s = load_scores(ROOT / scores / model / f"{dataset}.npz")
    z = np.load(ROOT / detectors / model / f"{dataset}.npz")
    assert np.array_equal(z["paths"], s.paths) and np.array_equal(z["correct"].astype(bool), s.correct), "photo order differs"
    assert np.array_equal(s.pred == s.labels, s.correct)
    multi, keep = rescore(s.pred, [Path(str(p)).name for p in s.paths], valid)
    if dataset in NEW_VERSIONS:  # same class folder as in the main set, too
        main = load_scores(ROOT / scores / model / "imagenet_v2.npz").paths
        shared = np.isin(s.paths, main)
        assert keep.sum() == (keep & shared).sum(), "a photo changed its class between the versions"
        print(f"{model} {dataset}: {shared.sum()} photos shared with the main set, {keep.sum()} of them with a valid label", flush=True)
    out = []
    for labels, ok in (("original", s.correct[keep]), ("all valid", multi[keep])):
        gain, boot = paired_gain(z["E_corrupted_all"][:, keep], z["D_clean_all"][:, keep], ok, seed=0)
        out.append(({"model": model, "labels": labels, "photos": len(ok), "wrong": int((~ok).sum()), "accuracy": float(ok.mean()),
                     "gain": gain}, boot))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", default=["imagenet_v2"])
    p.add_argument("--models", nargs="+", help="default: every model with saved detectors")
    p.add_argument("--scores", default="scores")
    p.add_argument("--detectors", default="scores_detectors")
    p.add_argument("--out", default="results/v2_multilabel.csv")
    args = p.parse_args()
    valid = valid_labels()
    models = args.models or sorted(d.name for d in (ROOT / args.detectors).iterdir() if d.is_dir())
    averages = [(n, g) for n, g in (("average, five ResNets", RESNETS), ("average, seven models", models)) if len(models) == 7]
    rows = [r for d in args.sets for r in one_set(d, models, averages, Parallel(5)(
        delayed(run)(m, valid, d, args.scores, args.detectors) for m in models))]
    for labels in ("original", "all valid"):
        family = [r for r in rows if r["labels"] == labels and r["p"] != ""]
        assert len(family) == len(models) * len(args.sets)
        for r, q in zip(family, holm([r["p"] for r in family])):
            r["p_holm"] = q
    for r in rows:
        q = "" if r["p_holm"] == "" else f" p_holm={r['p_holm']:.4f}"
        print(f"{r['heldout']:20s} {r['labels']:10s} {r['model']:22s} n={r['photos']} acc {r['accuracy']:.4f}  {r['gain']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]{q}")
    with open(ROOT / args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["heldout", "model", "labels", "photos", "wrong", "accuracy", "gain", "lo", "hi", "p", "p_holm", "small"])
        w.writeheader()
        w.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def one_set(dataset, models, averages, done) -> list[dict]:
    rows = []
    for i in range(2):
        block = [{"heldout": dataset, **r[i][0], "p": bootstrap_p(r[i][1]), "p_holm": ""} for r in done]
        boots = [r[i][1] for r in done]
        for name, members in averages:
            mine = [j for j, m in enumerate(models) if m in members]
            block.append({**block[0], "model": name, "wrong": "", "accuracy": float(np.mean([block[j]["accuracy"] for j in mine])),
                          "gain": float(np.mean([block[j]["gain"] for j in mine])), "p": "", "p_holm": ""})
            boots.append(np.mean([boots[j] for j in mine], axis=0))
        for r, b in zip(block, boots):
            r["lo"], r["hi"] = percentile_ci(b)
            r["small"] = "yes" if max(abs(r["lo"]), abs(r["hi"])) < MARGIN else "no"
        rows += block
    return rows


if __name__ == "__main__":
    main()
