"""Step 22 (CPU): what the drawn versions of the ImageNet-V2 photos look like (JOURNAL.md, section 27, check D).

    python scripts/22_drawn_examples.py

Writes report/figures/fig_drawn_examples.png: 8 photos, picked at random (see SEED), next to the four drawn versions the models see.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ftransfer.data import build_dataset  # noqa: E402

SETS = {"imagenet_v2": "photo", "imagenet_v2_cartoon": "cartoon", "imagenet_v2_lines1": "lines, σ = 0.7",
        "imagenet_v2_lines2": "lines, σ = 1.4", "imagenet_v2_lines3": "lines, σ = 2.8"}
SEED = 5  # the first seed whose 8 photos show no people


def main() -> None:
    cfg = json.loads((ROOT / "configs" / "experiment.json").read_text())
    data = {s: build_dataset(s, cfg)[0] for s in SETS}
    pick = np.sort(np.random.RandomState(SEED).choice(len(data["imagenet_v2"]), 8, replace=False))
    fig, axes = plt.subplots(len(SETS), len(pick), figsize=(len(pick) * 1.25, len(SETS) * 1.3))
    for row, (s, label) in zip(axes, SETS.items()):
        for ax, i in zip(row, pick):
            ax.imshow(data[s][i][0].permute(1, 2, 0).numpy())
            ax.set(xticks=[], yticks=[])
            for side in ax.spines.values():
                side.set_visible(False)
        row[0].set_ylabel(label, fontsize=8)
    fig.tight_layout(pad=0.3)
    fig.savefig(ROOT / "report" / "figures" / "fig_drawn_examples.png", dpi=200)
    print("photos:", *(data["imagenet_v2"].paths[i] for i in pick))


if __name__ == "__main__":
    main()
