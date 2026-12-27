"""Step 1 (GPU): run every model in a family over every dataset once, and cache
logits, penultimate features, labels and image paths.

    python scripts/01_extract.py --config configs/experiment.json --family imagenet --out cache

Runs on an Apple-silicon Mac (MPS), an NVIDIA GPU (CUDA) or the CPU; --device auto picks
the first available. One pass over each dataset feeds all models, so images are decoded
(and corrupted) only once. Existing cache files are skipped, so it is safe to rerun after
an interrupted run. Use --datasets to do a few at a time.

--limit N takes N images spread evenly over each dataset (smoke tests).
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
from ftransfer.runtime import resolve_device, spread_indices, use_fp16  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--family", required=True)
    p.add_argument("--datasets", nargs="*", help="default: every dataset in the family")
    p.add_argument("--models", nargs="*", help="default: every model in the family")
    p.add_argument("--out", default="cache")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="only N images, spread over the dataset (smoke tests)")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--worker-start", choices=["auto", "fork", "spawn"], default="auto",
                   help="how loader workers start. auto = fork on macOS: spawned workers there ran ~50x "
                        "slower per image (measured on an M5), fork matches the single-process speed")
    p.add_argument("--precision", choices=["auto", "fp32", "fp16"], default="auto",
                   help="auto = fp16 autocast on a GPU, fp32 on CPU. Check fp16 against fp32 with "
                        "scripts/compare_caches.py before a full run")
    args = p.parse_args()

    cfg = load_config(args.config)
    fam = cfg["families"][args.family]
    model_names = args.models or fam["models"]
    dataset_names = args.datasets or family_datasets(cfg, args.family)
    out = Path(args.out)
    device = resolve_device(args.device)
    fp16 = use_fp16(args.precision, device.type)
    cuda = device.type == "cuda"
    start = args.worker_start
    if start == "auto":
        start = "fork" if sys.platform == "darwin" else None
    mp_context = start if args.num_workers > 0 else None
    print(f"device={device.type} precision={'fp16' if fp16 else 'fp32'} workers={args.num_workers} ({mp_context or 'default'})")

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
            ds = Subset(ds, spread_indices(len(ds), args.limit).tolist())
        loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=cuda,
                            multiprocessing_context=mp_context)
        logits = {m: [] for m in models}
        feats = {m: [] for m in models}
        labels, index = [], []
        t0 = time.time()
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            for x, y, i in loader:
                x = x.to(device, non_blocking=cuda)  # non_blocking is unsafe on Apple MPS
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
                "limit": args.limit, "torch": torch.__version__, "device": device.type,
                "precision": "fp16" if fp16 else "fp32",
                "base_indices": info.get("base_indices")}
        for m in models:
            save_cache(out / m / f"{d}.npz", torch.cat(logits[m]).numpy(), torch.cat(feats[m]).numpy(),
                       labels, paths, info["class_subset"], {**meta, "model": m, "model_spec": cfg["models"][m]})
        print(json.dumps({"dataset": d, "n": int(len(labels)), "seconds": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
