"""Step 20 (CPU): does the harm on ImageNet-V2 remain when every valid label counts? (JOURNAL.md, section 27, check B)

    python scripts/20_v2_multilabel.py

Many ImageNet-V2 photos show more than one ImageNet class. Anzaku et al. ("Leveraging Human-Machine Interactions for
Computer Vision Dataset Quality Enhancement", github.com/esla/Multilabelfy, Apache-2.0) list every valid label. Here an
answer is right if it is any of them. The photos without a valid label are left out. Detector scores stay as they are, only
right and wrong change. "original" is the usual scoring on the same photos.

Downloads the label file once, at a fixed commit, into data/imagenetv2-multilabel/ and checks its sha256.
Writes results/v2_multilabel.csv: corrupted minus clean training (E minus D, failure AUROC), same detectors and resampling as
scripts/10_gain_split.py. p_holm is over the seven models, separately for each kind of label.
"""
from __future__ import annotations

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
    return np.array([int(p) in valid[n] for p, n in zip(pred, names)]), np.array([bool(valid[n]) for n in names])


def run(model: str, valid: dict):
    s = load_scores(ROOT / "scores" / model / "imagenet_v2.npz")
    z = np.load(ROOT / "scores_detectors" / model / "imagenet_v2.npz")
    assert np.array_equal(z["paths"], s.paths) and np.array_equal(z["correct"].astype(bool), s.correct), "photo order differs"
    assert np.array_equal(s.pred == s.labels, s.correct)
    multi, keep = rescore(s.pred, [Path(str(p)).name for p in s.paths], valid)
    out = []
    for labels, ok in (("original", s.correct[keep]), ("all valid", multi[keep])):
        gain, boot = paired_gain(z["E_corrupted_all"][:, keep], z["D_clean_all"][:, keep], ok, seed=0)
        out.append(({"model": model, "labels": labels, "photos": len(ok), "wrong": int((~ok).sum()), "accuracy": float(ok.mean()),
                     "gain": gain}, boot))
    return out


def main() -> None:
    valid = valid_labels()
    models = sorted(d.name for d in (ROOT / "scores_detectors").iterdir() if d.is_dir())
    done = Parallel(5)(delayed(run)(m, valid) for m in models)
    rows = []
    for i in range(2):
        block = [{**r[i][0], "p": bootstrap_p(r[i][1])} for r in done]
        assert len(block) == 7
        for r, q in zip(block, holm([r["p"] for r in block])):
            r["p_holm"] = q
        boots = [r[i][1] for r in done]
        for name, members in (("average, five ResNets", RESNETS), ("average, seven models", models)):
            mine = [j for j, m in enumerate(models) if m in members]
            block.append({**block[0], "model": name, "wrong": "", "accuracy": float(np.mean([block[j]["accuracy"] for j in mine])),
                          "gain": float(np.mean([block[j]["gain"] for j in mine])), "p": "", "p_holm": ""})
            boots.append(np.mean([boots[j] for j in mine], axis=0))
        for r, b in zip(block, boots):
            r["lo"], r["hi"] = percentile_ci(b)
            r["small"] = "yes" if max(abs(r["lo"]), abs(r["hi"])) < MARGIN else "no"
        rows += block
    for r in rows:
        q = "" if r["p_holm"] == "" else f" p_holm={r['p_holm']:.4f}"
        print(f"{r['labels']:10s} {r['model']:22s} n={r['photos']} acc {r['accuracy']:.4f}  {r['gain']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]{q}")
    with open(ROOT / "results" / "v2_multilabel.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "labels", "photos", "wrong", "accuracy", "gain", "lo", "hi", "p", "p_holm", "small"])
        w.writeheader()
        w.writerows({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)


if __name__ == "__main__":
    main()
