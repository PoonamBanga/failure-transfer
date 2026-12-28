"""Download and unpack the three sets that test our written prediction (JOURNAL.md, section 11).

    python scripts/fetch_new_shifts.py --base data      # about 8.4 GB of downloads, then make_config.py

    data/objectnet/<ImageNet class 0..999>/             ObjectNet, only classes that match exactly one ImageNet class
    data/imagenetv2-threshold0.7-format-val/<0..999>/   ImageNet-V2, slightly easier photos
    data/imagenetv2-top-images-format-val/<0..999>/     ImageNet-V2, the easiest photos

ObjectNet may only be used for testing: its authors don't allow training or tuning on it.
Archives already in data/downloads/ are not downloaded again. Every archive is checked against its checksum.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HUB = "https://huggingface.co/datasets"
OBJECTNET = {
    "0.tar": "055cb3c1bd7e0d7dc80a663efdd970b7d6322a626eb7521b639cfe8f4f487926",
    "1.tar": "7d2af830990443790279ecdee6d8e5e0983ef108db94fdbfa3b7293c2ebdbfda",
    "2.tar": "aec57ae5982ccf0009542f6a1109d916e47f6bc269c2d59e01607f1ee932567e",
    "3.tar": "420436fc1720a7f6279a72f1b4696aa24989482aece4ac70de8e8167fb74976b",
    "4.tar": "66f732fdf4a6eb664a76386a9075e670e0ca48097fd9354e567258410699208d",
    "5.tar": "54e8b9a1b4eb76fc4444cab1b3a982cdbcc61fbe46415fb57535ba15d06381e5",
}
V2 = {
    "imagenetv2-threshold0.7.tar.gz": "32142bfe998f9cfa4141be691f6a80eeb1e27b24bd532a668eb08c26d98897a2",
    "imagenetv2-top-images.tar.gz": "85e4ace30f3f0d660152062254b8759dda66267b27f7ec0fd8d5768f1073a04b",
}
V2_PHOTO = re.compile(r"^(imagenetv2-[a-z0-9.-]+-format-val)/(\d{1,3})/([\w-]+\.jpe?g)$")


def fetch(url, path, sha256):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-o", str(part), url], check=True)
        part.rename(path)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    if h.hexdigest() != sha256:
        sys.exit(f"{path} is damaged or has changed: delete it and run this again")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def unpack_objectnet(archive, out, classes) -> Counter:
    """Each photo NAME.jpg has a small file NAME.cls that holds its ObjectNet class number."""
    n, label = Counter(), {}
    with tarfile.open(archive) as tar:
        members = {m.name: m for m in tar if m.isfile()}
        for name, m in members.items():
            if name.endswith(".cls"):
                label[Path(name).stem] = tar.extractfile(m).read().decode().strip()
        for name, m in members.items():
            stem = Path(name).stem
            if not name.endswith(".jpg"):
                continue
            target = classes.get(label[stem])
            n["kept" if target is not None else "left out"] += 1
            if target is not None:
                write(out / str(target) / f"{archive.stem}-{stem}.jpg", tar.extractfile(m).read())
    return n


def unpack_v2(archive, base) -> Counter:
    n = Counter()
    with tarfile.open(archive) as tar:
        for m in tar:
            match = V2_PHOTO.match(m.name)
            if m.isfile() and match:
                write(base / match[1] / match[2] / match[3], tar.extractfile(m).read())
                n["kept"] += 1
    return n


def run(job):
    kind, url, path, sha256, base, classes = job
    fetch(url, path, sha256)
    return path.name, dict(unpack_objectnet(path, base / "objectnet", classes) if kind == "objectnet" else unpack_v2(path, base))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", default="data")
    args = p.parse_args()
    base = Path(args.base).resolve()
    classes = json.loads((ROOT / "configs/objectnet_classes.json").read_text())["classes"]
    jobs = [("objectnet", f"{HUB}/djghosh/wds_objectnet_test/resolve/main/test/{f}", base / "downloads/objectnet" / f, h, base, classes)
            for f, h in OBJECTNET.items()]
    jobs += [("v2", f"{HUB}/vaishaal/ImageNetV2/resolve/main/{f}", base / "downloads" / f, h, base, None) for f, h in V2.items()]
    with ProcessPoolExecutor(4) as pool:
        for name, n in pool.map(run, jobs):
            print(name, n, flush=True)


if __name__ == "__main__":
    main()
