"""Find dataset roots under /kaggle/input and check their layout, so the config doesn't depend
on Kaggle's mount prefix or on long auto-generated folder names.

Recommended Kaggle datasets (checked November 2026; attach these with "Add Input"):
    imagenet_val     tusonggao/imagenet-validation-dataset   imagenet_validation/<wnid>/*.JPEG (1000 x 50)
    imagenet_v2      derrickdaniel/imagenet-v2-test          .../imagenetv2-matched-frequency-format-val/<0..999>/
                     (also holds TFDS files and 10,000 shrunk unlabelled imagenet_*.jpeg: ignored)
    imagenet_r       mauricioalvarezj/imagenet-r             imagenet-r/<wnid>/ (200 classes, original files)
    imagenet_sketch  wanghaohan/imagenetsketch               sketch/<wnid>/ (the same files also sit under
                     imagenet-sketch/sketch/; we take one copy only)
    cifar10c         harshadakhatu/cifar-10-c                CIFAR-10-C/<corruption>.npy + labels.npy
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, Optional

WNID = re.compile(r"^n\d{8}$")
NUMERIC = re.compile(r"^\d+$")

SPECS = {
    "imagenet_val": {"names": {"imagenet_validation", "val"}, "pattern": WNID, "n_classes": 1000},
    "imagenet_v2": {"names": {"imagenetv2-matched-frequency-format-val"}, "pattern": NUMERIC, "n_classes": 1000},
    "imagenet_r": {"names": {"imagenet-r"}, "pattern": WNID, "n_classes": 200},
    "imagenet_sketch": {"names": {"sketch"}, "pattern": WNID, "n_classes": 1000},
}


def _class_dirs(path: str, pattern) -> int:
    try:
        return sum(1 for e in os.scandir(path) if e.is_dir() and pattern.match(e.name))
    except OSError:
        return 0


def find_roots(base: str = "/kaggle/input") -> Dict[str, Optional[str]]:
    """Walk `base` (without descending into class folders) and return, for each dataset, the
    shortest matching path whose class folders have the expected count and naming."""
    found = {k: [] for k in SPECS}
    found["cifar10c"] = []
    for dirpath, dirnames, filenames in os.walk(base):
        name = os.path.basename(dirpath)
        for key, spec in SPECS.items():
            if name in spec["names"] and _class_dirs(dirpath, spec["pattern"]) == spec["n_classes"]:
                found[key].append(dirpath)
        if "labels.npy" in filenames and "gaussian_noise.npy" in filenames:
            found["cifar10c"].append(dirpath)
        # don't list the images inside class folders: it's slow and never needed
        dirnames[:] = [d for d in dirnames if not (WNID.match(d) or NUMERIC.match(d))]
    return {k: (min(v, key=len) if v else None) for k, v in found.items()}


def check_roots(roots: Dict[str, Optional[str]]) -> None:
    """Print image counts per dataset as a sanity check against the official numbers."""
    expected = {"imagenet_val": 50000, "imagenet_v2": 10000, "imagenet_r": 30000, "imagenet_sketch": 50889}
    exts = {".jpg", ".jpeg", ".png"}
    for key, root in roots.items():
        if root is None:
            print(f"MISSING  {key}: attach the dataset (see ftransfer/kaggle_paths.py)")
            continue
        if key == "cifar10c":
            n = len(list(Path(root).glob("*.npy"))) - 1
            print(f"ok       {key:16s} {n} corruption files (expect 19)   {root}")
            continue
        n = sum(1 for p in Path(root).glob("*/*") if p.suffix.lower() in exts)
        flag = "ok     " if n == expected[key] else "CHECK  "
        print(f"{flag}  {key:16s} {n:6d} images (expect {expected[key]})   {root}")
