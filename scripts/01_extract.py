"""Step 1 (GPU): run every model in a family over every dataset once, and cache
logits, penultimate features, labels and image paths.

    python scripts/01_extract.py --config configs/experiment.json --family imagenet --out cache

One pass over each dataset feeds all models, so images are decoded (and corrupted)
only once. Existing cache files are skipped, so it is safe to rerun after a Kaggle
session ends. Use --datasets to do a few at a time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Subset  # noqa: E402

from ftransfer.cache import save_cache  # noqa: E402
from ftransfer.config import family_datasets, load_config  # noqa: E402
from ftransfer.data import build_dataset  # noqa: E402
from ftransfer.models import build_model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--family", required=True)
    p.add_argument("--datasets", nargs="*", help="default: every dataset in the family")
    p.add_argument("--models", nargs="*", help="default: every model in the family")
    p.add_argument("--out", default="cache")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="only the first N images (smoke tests)")
    args = p.parse_args()

    cfg = load_config(args.config)
    fam = cfg["families"][args.family]
    model_names = args.models or fam["models"]
    dataset_names = args.datasets or family_datasets(cfg, args.family)
    out = Path(args.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    todo = [d for d in dataset_names if not all((out / m / f"{d}.npz").exists() for m in model_names)]
    if not todo:
        print("everything is already cached")
        return
    print(f"datasets to extract: {todo}")

    models = {}
    for m in model_names:
        models[m] = build_model(cfg["models"][m]).to(device).eval()
        print(f"loaded {m}")

    for d in todo:
        ds, info = build_dataset(d, cfg)
        if args.limit:
            ds = Subset(ds, range(min(args.limit, len(ds))))
        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=True)
        logits = {m: [] for m in models}
        feats = {m: [] for m in models}
        labels, index = [], []
        t0 = time.time()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            for x, y, i in loader:
                x = x.to(device, non_blocking=device.type == "cuda")  # unsafe on Apple MPS
                for m, model in models.items():
                    lg, ft = model(x)
                    logits[m].append(lg.float().cpu())
                    feats[m].append(ft.float().cpu())
                labels.append(y)
                index.append(i)
        labels = torch.cat(labels).numpy()
        index = torch.cat(index).numpy()
        base = ds.dataset if isinstance(ds, Subset) else ds
        paths = np.asarray(base.paths)[index]
        meta = {"dataset": d, "family": args.family, "entry": cfg["datasets"][d], "n": int(len(labels)),
                "limit": args.limit, "torch": torch.__version__,
                "base_indices": info.get("base_indices")}
        for m in models:
            save_cache(out / m / f"{d}.npz", torch.cat(logits[m]).numpy(), torch.cat(feats[m]).numpy(),
                       labels, paths, info["class_subset"], {**meta, "model": m, "model_spec": cfg["models"][m]})
        print(json.dumps({"dataset": d, "n": int(len(labels)), "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
