"""Experiment configuration (see configs/experiment.example.json).

Each dataset entry has:
    type     how to load it (see data.py)
    family   which in-distribution it belongs to ("imagenet", "cifar10")
    role     "id", "id_fit", "shift", or "matched" (corrupted versions of the clean test photos, one
             per photo; kept out of the benchmark and only used as training data by 06_main_table.py)
    kind     for shifts: "natural" or "synthetic"; "new_natural" and "drawn" are for testing only
    group    for shifts: leave-one-shift-out holds out a whole group at once,
             e.g. both severities of one corruption. Defaults to the dataset name.

"*_grid" entries expand into one dataset per corruption x severity.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

GRID_TYPES = {"imagenet_val_corrupted_grid": "imagenet_val_corrupted", "cifar10c_grid": "cifar10c"}


def expand_datasets(datasets: Dict[str, dict]) -> Dict[str, dict]:
    out = {}
    for name, entry in datasets.items():
        if entry["type"] in GRID_TYPES:
            common = {k: v for k, v in entry.items() if k not in ("type", "corruptions", "severities")}
            for corruption in entry["corruptions"]:
                for severity in entry["severities"]:
                    out[f"{name}-{corruption}-s{severity}"] = {
                        **common, "type": GRID_TYPES[entry["type"]], "corruption": corruption,
                        "severity": severity, "group": f"{name}-{corruption}",
                    }
        else:
            out[name] = dict(entry)
    for name, e in out.items():
        e.setdefault("group", name)
    return out


def load_config(path) -> dict:
    cfg = json.loads(Path(path).read_text())
    cfg["datasets"] = expand_datasets(cfg["datasets"])
    return cfg


def family_datasets(cfg: dict, family: str, role: str = None) -> List[str]:
    return [n for n, e in cfg["datasets"].items()
            if e["family"] == family and (role is None or e["role"] == role)]
