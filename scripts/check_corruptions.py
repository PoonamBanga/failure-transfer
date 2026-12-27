"""Run before extraction: apply every corruption in the config to a dummy 224x224
image and report which ones fail or are very slow.

imagecorruptions 1.1.2 (Dec 2020, the latest release) calls scikit-image's
gaussian(..., multichannel=True), which recent scikit-image versions removed
(GitHub issue #30). Corruptions that use it (e.g. glass_blur, gaussian_blur) fail
there. Drop any failing corruption from the config, and say which ones you used.
(`fog` also used np.float_, removed in NumPy 2; ftransfer.data.import_corrupt restores it.)

    python scripts/check_corruptions.py --config configs/experiment.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ftransfer.config import load_config  # noqa: E402
from ftransfer.data import import_corrupt  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    args = p.parse_args()

    corrupt = import_corrupt()
    cfg = load_config(args.config)
    pairs = sorted({(e["corruption"], e["severity"]) for e in cfg["datasets"].values()
                    if e["type"] == "imagenet_val_corrupted"})
    img = (np.random.RandomState(0).rand(224, 224, 3) * 255).astype(np.uint8)
    failed = []
    for name, sev in pairs:
        t0 = time.time()
        try:
            out = corrupt(img, corruption_name=name, severity=sev)
            assert out.shape == img.shape, out.shape
            print(f"ok    {name:20s} s{sev}  {1000 * (time.time() - t0):7.1f} ms/image")
        except Exception as e:  # noqa: BLE001
            failed.append(name)
            print(f"FAIL  {name:20s} s{sev}  {type(e).__name__}: {e}")
    if failed:
        sys.exit(f"remove or fix: {sorted(set(failed))}")


if __name__ == "__main__":
    main()
