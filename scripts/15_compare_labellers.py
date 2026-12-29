"""Step 15: how often do the two people who labelled the images by hand agree?

    python scripts/15_compare_labellers.py        # first round
    python scripts/15_compare_labellers.py --second data/labelling_friend/labels_second_round.csv \\
        --out results/label_agreement_round2.csv  # 15 look-alike animals answered again under a clearer rule

Both labelled the same screens, so one key decodes both. Images shown twice count once, with the first answer. Writes
a table: for each test set, the share of equal answers and Cohen's kappa (agreement beyond chance),
for all five answers and for the plain question "is this a true model error or not?".
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("read_labels", ROOT / "scripts" / "08_read_labels.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def kappa(a: list, b: list) -> float:
    n, ca, cb = len(a), Counter(a), Counter(b)
    chance = sum(ca[k] * cb[k] for k in ca) / n**2
    return (sum(x == y for x, y in zip(a, b)) / n - chance) / (1 - chance) if chance < 1 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=Path, default=ROOT / "data/labelling/key.csv")
    ap.add_argument("--first", type=Path, default=ROOT / "data/labelling/labels.csv")
    ap.add_argument("--second", type=Path, default=ROOT / "data/labelling_friend/labels_first_round.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "results/label_agreement_round1.csv")
    args = ap.parse_args()

    key = _mod.read(args.key)
    ids = [i for i, k in key.items() if not k["repeat_of"]]
    one, two = ({i: _mod.decode(lab[i]["answer"].strip(), key[i]["label_is"]) for i in ids}
                for lab in (_mod.read(args.first), _mod.read(args.second)))
    rows = []
    for name in ["all"] + sorted({key[i]["dataset"] for i in ids}):
        use = [i for i in ids if name in ("all", key[i]["dataset"])]
        for question, f in (("five answers", lambda v: v), ("true model error or not", lambda v: v == "model_error")):
            a, b = [f(one[i]) for i in use], [f(two[i]) for i in use]
            same = sum(x == y for x, y in zip(a, b))
            lo, hi = _mod.wilson(same, len(use))
            rows.append({"dataset": name, "question": question, "same": same, "out_of": len(use), "share": f"{same / len(use):.3f}",
                         "low": f"{lo:.3f}", "high": f"{hi:.3f}", "kappa": f"{kappa(a, b):.3f}"})
            print(f"{name:16s} {question:24s} {same:3d} of {len(use):3d}  kappa {rows[-1]['kappa']}")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
