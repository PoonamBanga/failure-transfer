"""Find the datasets under a folder, check their image counts, and write configs/experiment.json.

    python scripts/make_config.py --base data          # on a Mac: datasets downloaded into the repo's data/ (git-ignored)
    python scripts/make_config.py --base /kaggle/input  # on Kaggle

Expected downloads, run from inside data/ (see ftransfer/kaggle_paths.py for the layouts):
    kaggle datasets download -p imagenet-validation-dataset --unzip tusonggao/imagenet-validation-dataset
    kaggle datasets download -p imagenet-v2-test --unzip derrickdaniel/imagenet-v2-test
    kaggle datasets download -p imagenet-r --unzip mauricioalvarezj/imagenet-r
    kaggle datasets download -p imagenetsketch --unzip wanghaohan/imagenetsketch
Optional, from the repo root: python scripts/fetch_train_subset.py  (-> data/imagenet-train-subset)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ftransfer.kaggle_paths import check_roots, find_roots  # noqa: E402

# optional test sets from scripts/fetch_new_shifts.py
NEW_SHIFTS = {"objectnet": "objectnet", "imagenet_v2_threshold": "imagenetv2-threshold0.7-format-val",
              "imagenet_v2_top": "imagenetv2-top-images-format-val"}
REQUIRED = ["imagenet_val", "imagenet_v2", "imagenet_r", "imagenet_sketch"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="folder that holds the downloaded datasets")
    p.add_argument("--template", default=str(ROOT / "configs/experiment.example.json"))
    p.add_argument("--out", default=str(ROOT / "configs/experiment.json"))
    args = p.parse_args()

    roots = find_roots(str(Path(args.base).expanduser().resolve()))
    check_roots(roots)
    missing = [k for k in REQUIRED if not roots[k]]
    if missing:
        sys.exit(f"not found under {args.base}: {missing}")

    cfg = json.loads(Path(args.template).read_text())
    for key in REQUIRED:
        cfg["datasets"][key]["root"] = roots[key]
    if roots["cifar10c"]:
        cfg["datasets"]["cifar10c"]["root"] = roots["cifar10c"]
    train = Path(args.base).expanduser().resolve() / "imagenet-train-subset"
    if (train / "manifest.json").exists():  # optional fitting set, see scripts/fetch_train_subset.py
        cfg["datasets"]["imagenet_train100"]["root"] = str(train)
    else:
        cfg["datasets"].pop("imagenet_train100", None)
    for key, folder in NEW_SHIFTS.items():
        path = Path(args.base).expanduser().resolve() / folder
        if path.is_dir():
            cfg["datasets"][key]["root"] = str(path)
        else:
            cfg["datasets"].pop(key, None)
    Path(args.out).write_text(json.dumps(cfg, indent=1) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
