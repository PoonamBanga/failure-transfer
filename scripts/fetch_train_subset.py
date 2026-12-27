"""Download a class-balanced subset of the ImageNet training set (default: 100 images per class).

Why: Mahalanobis, kNN and GDA learn what "familiar" looks like from fitting images. The main run
fits them on 20 ImageNet val images per class; this subset lets us refit them on 100 training
images per class and check whether the OOD scores were held back by too little fitting data.

Source: the Kaggle dataset hmendonca/imagenet-1k-tfrecords-ilsvrc2012-part-1, which stores the
ILSVRC2012 training set as 1,024 TFRecord shards (train-00500 .. train-01023 in part 1). The
standard TF build script shuffles the training images before sharding, so each shard is a random
sample of ~1,250 images over all classes. Each record keeps the original JPEG bytes, the WordNet
ID and the original file name, so no image is decoded or re-encoded here.

Selection is deterministic: images are taken in (shard, position) order and the first
--per-class images of each class are kept, whatever order the downloads finish in.

    python scripts/fetch_train_subset.py --first-shard 500 --num-shards 144 --jobs 8
"""
import argparse
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DATASET = "hmendonca/imagenet-1k-tfrecords-ilsvrc2012-part-1"
WNID = re.compile(r"^n\d{8}$")


# ---------------------------------------------------------------- TFRecord / tf.train.Example

def _varint(b, i):
    result = shift = 0
    while True:
        x = b[i]
        i += 1
        result |= (x & 0x7F) << shift
        shift += 7
        if x < 0x80:
            return result, i


def _fields(b):
    """Yield (field_number, value) for a protobuf message (varint or length-delimited fields)."""
    i = 0
    while i < len(b):
        key, i = _varint(b, i)
        f, wire = key >> 3, key & 7
        if wire == 0:
            v, i = _varint(b, i)
        elif wire == 2:
            n, i = _varint(b, i)
            v = b[i:i + n]
            i += n
        elif wire == 1:
            v = b[i:i + 8]
            i += 8
        elif wire == 5:
            v = b[i:i + 4]
            i += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield f, v


def parse_example(data) -> dict:
    """tf.train.Example -> {key: bytes} for its BytesList features (all we need)."""
    out = {}
    for _, features in _fields(data):              # Example.features
        for _, entry in _fields(features):         # Features.feature (map entries)
            kv = dict(_fields(entry))
            key = bytes(kv[1]).decode()
            for kind, payload in _fields(kv[2]):   # Feature oneof: 1 = BytesList
                if kind == 1:
                    vals = [v for _, v in _fields(payload)]
                    if vals:
                        out[key] = bytes(vals[0])
    return out


def read_tfrecords(fh):
    """Yield the payload of each record in a TFRecord stream (CRCs skipped: the zip has its own)."""
    while True:
        head = fh.read(12)
        if not head:
            return
        if len(head) < 12:
            raise IOError("truncated TFRecord header")
        (n,) = struct.unpack("<Q", head[:8])
        data = fh.read(n)
        if len(data) != n or len(fh.read(4)) != 4:
            raise IOError("truncated TFRecord")
        yield data


# ---------------------------------------------------------------- download + unpack one shard

def shard_name(k: int) -> str:
    return f"train-{k:05d}-of-01024"


def fetch_shard(k: int, tmp: Path, out: Path, wnids: set, kaggle: str, retries: int = 4) -> dict:
    done = out / ".done" / f"{k:05d}.json"
    if done.exists():
        return json.loads(done.read_text())
    name = shard_name(k)
    zpath = tmp / f"{name}.zip"
    for attempt in range(retries):
        if zpath.exists() and zipfile.is_zipfile(zpath):
            break
        zpath.unlink(missing_ok=True)
        r = subprocess.run([kaggle, "datasets", "download", DATASET, "-f", name, "-p", str(tmp), "-q"],
                           capture_output=True, text=True)
        if r.returncode != 0 or not zipfile.is_zipfile(zpath):
            time.sleep(30 * (attempt + 1))
    else:
        raise RuntimeError(f"shard {k}: download failed after {retries} tries")

    counts = Counter()
    with zipfile.ZipFile(zpath) as z, z.open(name) as fh:
        for pos, rec in enumerate(read_tfrecords(fh)):
            ex = parse_example(rec)
            wnid = ex["image/class/synset"].decode()
            if wnid not in wnids or not WNID.match(wnid):
                raise ValueError(f"shard {k} record {pos}: unexpected class {wnid!r}")
            if ex.get("image/format", b"JPEG") != b"JPEG":
                raise ValueError(f"shard {k} record {pos}: not a JPEG")
            orig = Path(ex["image/filename"].decode()).stem
            if not re.match(r"^n\d{8}_\d+$", orig):
                orig = "img"
            # shard and position first, so sorted file names give the deterministic order
            dest = out / wnid / f"s{k:05d}_{pos:04d}_{orig}.JPEG"
            dest.write_bytes(ex["image/encoded"])
            counts[wnid] += 1
    zpath.unlink()
    info = {"shard": k, "images": sum(counts.values())}
    done.write_text(json.dumps(info))
    return info


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/imagenet-train-subset")
    ap.add_argument("--tmp", default="data/_shards")
    ap.add_argument("--val-root", default="data/imagenet-validation-dataset",
                    help="any folder with the 1000 WordNet-ID class folders (only names are read)")
    ap.add_argument("--first-shard", type=int, default=500)
    ap.add_argument("--num-shards", type=int, default=144)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--kaggle", default=shutil.which("kaggle") or str(Path(sys.executable).with_name("kaggle")))
    args = ap.parse_args()

    val_root = Path(args.val_root)
    wnids = sorted({d.name for d in val_root.rglob("n*") if d.is_dir() and WNID.match(d.name)})
    if len(wnids) != 1000:
        raise SystemExit(f"expected 1000 class folders under {val_root}, found {len(wnids)}")
    out, tmp = Path(args.out), Path(args.tmp)
    for w in wnids:
        (out / w).mkdir(parents=True, exist_ok=True)
    (out / ".done").mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)

    shards = list(range(args.first_shard, args.first_shard + args.num_shards))
    t0, total = time.time(), 0
    with ThreadPoolExecutor(args.jobs) as pool:
        futs = {pool.submit(fetch_shard, k, tmp, out, set(wnids), args.kaggle): k for k in shards}
        for n, f in enumerate(as_completed(futs), 1):
            info = f.result()
            total += info["images"]
            print(f"[{n}/{len(shards)}] shard {info['shard']}: {info['images']} images "
                  f"(total {total}, {time.time() - t0:.0f}s)", flush=True)

    # keep the first --per-class images of each class in (shard, position) order
    kept = {}
    for w in wnids:
        files = sorted(p for p in (out / w).iterdir() if p.suffix == ".JPEG")
        for p in files[args.per_class:]:
            p.unlink()
        kept[w] = min(len(files), args.per_class)
    vals = sorted(kept.values())
    manifest = {"source": DATASET, "shards": [shard_name(k) for k in shards], "per_class": args.per_class,
                "images": sum(vals), "min_per_class": vals[0], "max_per_class": vals[-1],
                "classes_below_target": sum(v < args.per_class for v in vals),
                "order": "first per_class images per class by (shard, position in shard)"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
