"""Step 8: turn the hand labels into a table.

    python scripts/08_read_labels.py

Reads data/labelling/labels.csv (the labeller's answers) and key.csv (which name was the dataset's label), and writes
results/hand_labels.csv. Images that were shown twice are counted once, using the first answer; the second answer is only
used to check how consistent the labeller was.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["model_error", "both_fit", "only_model_fits", "neither_fits", "cannot_tell"]


def decode(answer: str, label_is: str) -> str:
    """What an answer means, once we know whether A or B was the dataset's label."""
    if answer in ("A", "B"):
        return "model_error" if answer == label_is else "only_model_fits"
    return {"both": "both_fit", "neither": "neither_fits", "unsure": "cannot_tell"}[answer]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% range for a share, k out of n."""
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def read(path: Path) -> dict[str, dict]:
    with open(path, newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "data" / "labelling")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "hand_labels.csv")
    args = ap.parse_args()

    labels, key = read(args.dir / "labels.csv"), read(args.dir / "key.csv")
    missing = [i for i in key if not labels.get(i, {}).get("answer", "").strip()]
    if missing:
        raise SystemExit(f"{len(missing)} images have no answer yet: {', '.join(missing[:10])}")
    verdict = {i: decode(labels[i]["answer"].strip(), k["label_is"]) for i, k in key.items()}
    first = [i for i, k in key.items() if not k["repeat_of"]]
    again = [i for i, k in key.items() if k["repeat_of"]]

    rows = []
    for name in ["all"] + sorted({key[i]["dataset"] for i in first}):
        ids = [i for i in first if name in ("all", key[i]["dataset"])]
        count = Counter(verdict[i] for i in ids)
        for g in GROUPS:
            lo, hi = wilson(count[g], len(ids))
            rows.append({"dataset": name, "group": g, "images": count[g], "out_of": len(ids),
                         "share": f"{count[g] / len(ids):.3f}", "low": f"{lo:.3f}", "high": f"{hi:.3f}"})
        print(f"{name:16s} n={len(ids):3d}  " + "  ".join(f"{g}={count[g]}" for g in GROUPS))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    same = sum(verdict[i] == verdict[key[i]["repeat_of"]] for i in again)
    breed = sum("breed" in labels[i]["note"].lower() for i in first if verdict[i] == "cannot_tell")
    print(f"same answer on repeated images: {same} of {len(again)}")
    print(f"'cannot tell' images noted as breeds or close species: {breed} of {sum(verdict[i] == 'cannot_tell' for i in first)}")


if __name__ == "__main__":
    main()
