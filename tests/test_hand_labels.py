"""Hand labels are decoded with the key, and repeated images are counted once."""
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _write(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)


def test_hand_labels_are_decoded_and_repeats_counted_once(tmp_path):
    _write(tmp_path / "key.csv", ["id", "repeat_of", "dataset", "label_is"],
           [[1, "", "v2", "A"], [2, "", "v2", "B"], [3, "", "r", "A"], [4, "", "r", "B"], [5, "", "r", "B"], [6, 1, "v2", "B"]])
    # 1: label fits, 2: only the model's answer fits, 6: image 1 again with A and B swapped
    _write(tmp_path / "labels.csv", ["id", "answer", "note"],
           [[1, "A", ""], [2, "A", ""], [3, "both", ""], [4, "neither", ""], [5, "unsure", "Breed"], [6, "B", ""]])
    out = tmp_path / "out.csv"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "08_read_labels.py"), "--dir", str(tmp_path), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    with open(out, newline="") as f:
        got = {(x["dataset"], x["group"]): (x["images"], x["out_of"]) for x in csv.DictReader(f)}
    for g in ("model_error", "both_fit", "only_model_fits", "neither_fits", "cannot_tell"):
        assert got["all", g] == ("1", "5")
    assert got["v2", "model_error"] == ("1", "2")
    assert "repeated images: 1 of 1" in r.stdout
