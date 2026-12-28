"""Step 12: do the test sets contain photos the failure detectors were trained or tuned on?

    python scripts/12_near_duplicates.py --out results/near_duplicates.csv

The detectors learn from ImageNet validation photos (fit, calib and test split), so we look for near-copies of those in
every test set. Two steps:
    1. for every test photo, its most similar validation photo according to two different networks (cosine similarity
       of the saved features); the --check most similar pairs of each network go on
    2. compare the photos of these pairs themselves, as small grey pictures and also mirrored. A correlation of at
       least --same counts as a near-copy.
Copies that were heavily edited or cropped can be missed. `--sheet` saves the closest pairs as a picture to look at.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from ftransfer.cache import load_scores  # noqa: E402
from ftransfer.config import load_config  # noqa: E402
from ftransfer.data import build_dataset  # noqa: E402
from ftransfer.runtime import resolve_device  # noqa: E402


def features(path, device):
    z = np.load(path)
    x = torch.from_numpy(z["features"].astype(np.float32))
    return torch.nn.functional.normalize(x, dim=1).to(device), z["paths"]


def nearest(x, bank, step=2048):
    sims, idx = zip(*[(x[i:i + step] @ bank.T).max(1) for i in range(0, len(x), step)])
    return torch.cat(sims).cpu().numpy(), torch.cat(idx).cpu().numpy()


def small_grey(ds, i, size=32):
    x = ds[i][0].numpy().mean(0)
    x = np.asarray(Image.fromarray(x.astype(np.uint8)).resize((size, size), Image.BOX), dtype=np.float64)
    return (x - x.mean()) / max(x.std(), 1e-6)


def alike(a, b):
    return max((a * b).mean(), (a[:, ::-1] * b).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/experiment.json")
    p.add_argument("--cache", default="cache")
    p.add_argument("--scores", default="scores")
    p.add_argument("--id-dataset", default="imagenet_val")
    p.add_argument("--models", nargs="*", default=["resnet50", "clip_b32"])
    p.add_argument("--datasets", nargs="*", default=["imagenet_v2", "imagenet_r", "imagenet_sketch", "objectnet",
                                                     "imagenet_v2_threshold", "imagenet_v2_top"])
    p.add_argument("--check", type=int, default=1000)
    p.add_argument("--same", type=float, default=0.9)
    p.add_argument("--sheet", help="folder for a picture of the closest pairs of every test set")
    p.add_argument("--out", default="results/near_duplicates.csv")
    args = p.parse_args()
    cfg, device = load_config(args.config), resolve_device("auto")
    val, _ = build_dataset(args.id_dataset, cfg)
    split = {q: "fit" for q in val.paths}
    for s in ("calib", "test"):
        split.update({q: s for q in load_scores(Path(args.scores) / args.models[0] / f"id_{s}.npz").paths})
    where = {q: i for i, q in enumerate(val.paths)}

    pairs = {d: set() for d in args.datasets}
    for m in args.models:
        bank, bank_paths = features(Path(args.cache) / m / f"{args.id_dataset}.npz", device)
        for d in args.datasets:
            x, paths = features(Path(args.cache) / m / f"{d}.npz", device)
            sim, idx = nearest(x, bank)
            pairs[d] |= {(str(paths[i]), str(bank_paths[idx[i]])) for i in np.argsort(-sim)[:args.check]}

    rows = []
    for d in args.datasets:
        ds, _ = build_dataset(d, cfg)
        at = {q: i for i, q in enumerate(ds.paths)}
        found = sorted(((alike(small_grey(ds, at[a]), small_grey(val, where[b])), a, b) for a, b in pairs[d]), reverse=True)
        copies = [f for f in found if f[0] >= args.same]
        print(f"{d}: {len(ds)} photos, {len(found)} pairs compared, {len({a for _, a, _ in copies})} near-copies "
              f"({sum(split[b] == 'test' for _, _, b in copies)} pairs with the photos the detectors learn from)", flush=True)
        rows += [{"dataset": d, "photo": a, "validation_photo": b, "split": split[b], "correlation": round(c, 3)} for c, a, b in copies]
        if args.sheet:
            sheet = Image.new("RGB", (12 * 112, 4 * 224))
            for k, (_, a, b) in enumerate(found[:24]):
                for j, (source, i) in enumerate(((ds, at[a]), (val, where[b]))):
                    pic = Image.fromarray(source[i][0].permute(1, 2, 0).numpy()).resize((112, 112))
                    sheet.paste(pic, (k % 12 * 112, (k // 12) * 224 + j * 112))
            Path(args.sheet).mkdir(parents=True, exist_ok=True)
            sheet.crop((0, 0, 1344, 448)).save(Path(args.sheet) / f"{d}.png")
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "photo", "validation_photo", "split", "correlation"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} pairs to {args.out}")


if __name__ == "__main__":
    main()
