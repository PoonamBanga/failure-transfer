"""Dataset loaders. Every dataset yields (uint8 image tensor CxHxW, label, index).

Images leave the loader as uint8 after a *common* geometric transform, and each
model applies its own normalisation on the GPU. That lets one pass over the
data feed all three models, and every model sees exactly the same pixels,
including the same corruption noise.

ImageNet geometry: Resize(256, bicubic) + CenterCrop(224) for every model.
That differs slightly from each model's recommended crop, so accuracies can be
a little below published numbers. Report this.

Supported `type`s:
    imagenet_folder         class subfolders named by WordNet ID (val, -R, -Sketch)
    imagenet_v2             class subfolders named 0..999
    objectnet               the same, but only some classes, and photos with a red border to cut off
    imagenet_val_corrupted  a fixed subset of the ImageNet val *test split*, corrupted
                            on the fly with the `imagecorruptions` package
    imagenet_val_corrupted_mix  every photo of that test split once, each with one random corruption
    imagenet_v2_drawn       the photos of an imagenet_v2 dataset, turned into a cartoon or a line drawing
    cifar10                 torchvision CIFAR-10 (train or test)
    cifar10c                CIFAR-10-C .npy files (one file per corruption, 5 severities)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- splits

def stratified_splits(labels, sizes: Dict[str, int], seed: int = 0) -> Dict[str, np.ndarray]:
    """Split indices into named parts (e.g. fit/calib/test) with each class divided in the
    same proportions. `sizes` gives the target size of each part; they must sum to len(labels)."""
    labels = np.asarray(labels)
    total = sum(sizes.values())
    if total != len(labels):
        raise ValueError(f"split sizes sum to {total}, dataset has {len(labels)} items")
    names = list(sizes)
    fractions = np.cumsum([sizes[n] / total for n in names])
    rng = np.random.RandomState(seed)
    parts = {n: [] for n in names}
    for c in np.unique(labels):
        idx = rng.permutation(np.nonzero(labels == c)[0])
        cuts = np.r_[0, np.round(fractions * len(idx)).astype(int)]
        for n, a, b in zip(names, cuts[:-1], cuts[1:]):
            parts[n].append(idx[a:b])
    return {n: np.sort(np.concatenate(p)) for n, p in parts.items()}


# ---------------------------------------------------------------- transforms

def imagenet_geometry():
    import torchvision.transforms as T
    return T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])


def pil_to_uint8_tensor(img: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.array(img, dtype=np.uint8, copy=True)).permute(2, 0, 1)


def import_corrupt():
    """imagecorruptions 1.1.2 uses np.float_ (in `fog`), which NumPy 2.0 removed. np.float_ was
    an alias of np.float64, so restoring the alias leaves the corruption unchanged."""
    if not hasattr(np, "float_"):
        np.float_ = np.float64
    from imagecorruptions import corrupt
    return corrupt


def corrupt_pil(img: Image.Image, corruption: str, severity: int, seed: int) -> Image.Image:
    corrupt = import_corrupt()
    np.random.seed(seed % (2 ** 32))  # several corruptions draw from numpy's global RNG
    out = corrupt(np.asarray(img), corruption_name=corruption, severity=severity)
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)))


# Drawings of photos (JOURNAL.md, section 27, check D). The settings were fixed on 8 photos before any model saw them.

def _gray01(img):
    return np.asarray(img.convert("L"), dtype=np.float64) / 255.0


def _xdog(gray, sigma, k=1.6, tau=0.98, eps=-0.005, phi=200.0):
    """Line detector of Winnemöller et al. (2012): 1 = paper, 0 = ink."""
    d = gaussian_filter(gray, sigma) - tau * gaussian_filter(gray, k * sigma)
    return np.clip(np.where(d >= eps, 1.0, 1.0 + np.tanh(phi * (d - eps))), 0.0, 1.0)


def _median(img, size, times):
    for _ in range(times):
        img = img.filter(ImageFilter.MedianFilter(size))
    return img


def draw_pil(img: Image.Image, style: str, level) -> Image.Image:
    """style "lines": level is the sigma of the line detector. style "cartoon": level is the number of colours."""
    if style == "lines":
        e = _xdog(_gray01(_median(img, 3, 1)), level)
        return Image.fromarray(np.stack([np.uint8(np.round(255 * e))] * 3, -1))
    if style == "cartoon":
        s = _median(img, 5, 2)
        flat = s.quantize(colors=level, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
        e = _xdog(_gray01(s), 1.0)
        return Image.fromarray(np.uint8(np.round(np.asarray(flat, dtype=np.float64) * e[..., None])))
    raise ValueError(f"unknown drawing style {style!r}")


# ---------------------------------------------------------------- datasets

def list_folder_samples(root, folder_to_label: Dict[str, int]) -> List[Tuple[str, int]]:
    root = Path(root)
    samples = []
    for folder in sorted(os.listdir(root)):
        p = root / folder
        if not p.is_dir() or folder.startswith("."):  # e.g. .done from fetch_train_subset.py
            continue
        if folder not in folder_to_label:
            raise KeyError(f"folder {folder!r} in {root} is not a known class")
        for f in sorted(p.iterdir()):
            if f.suffix.lower() in IMG_EXTS:
                samples.append((f"{folder}/{f.name}", folder_to_label[folder]))
    if not samples:
        raise FileNotFoundError(f"no images found under {root}")
    return samples


def imagenet_wnids(val_root) -> List[str]:
    """The 1000 WordNet IDs in sorted order, which is the standard class-index order."""
    wnids = sorted(d for d in os.listdir(val_root) if (Path(val_root) / d).is_dir())
    if len(wnids) != 1000:
        raise ValueError(f"expected 1000 class folders in {val_root}, found {len(wnids)}. "
                         "The ImageNet val set must be arranged in WordNet-ID subfolders.")
    return wnids


class FolderDataset(Dataset):
    def __init__(self, root, samples: List[Tuple[str, int]], geometry=None,
                 corruption=None, severity=None, seed: int = 0, border: int = 0, drawing=None):
        """corruption and severity: one value for all images, or one per image (lists).
        border: pixels to cut off every side of the original image first.
        drawing: (style, level) for draw_pil, applied after the crop like a corruption."""
        self.root = Path(root)
        self.samples = samples
        self.geometry = geometry
        self.corruption, self.severity, self.seed = corruption, severity, seed
        self.border = border
        self.drawing = drawing

    def __len__(self):
        return len(self.samples)

    @property
    def labels(self) -> np.ndarray:
        return np.array([s[1] for s in self.samples])

    @property
    def paths(self) -> List[str]:
        return [s[0] for s in self.samples]

    def __getitem__(self, i):
        rel, label = self.samples[i]
        img = Image.open(self.root / rel).convert("RGB")
        if self.border:
            b = self.border
            img = img.crop((b, b, img.width - b, img.height - b))
        if self.geometry is not None:
            img = self.geometry(img)
        if self.corruption:
            c, s = self.corruption, self.severity
            if not isinstance(c, str):
                c, s = c[i], s[i]
            img = corrupt_pil(img, c, s, seed=self.seed * 1_000_003 + i)
        if self.drawing:
            img = draw_pil(img, *self.drawing)
        return pil_to_uint8_tensor(img), label, i


class ArrayDataset(Dataset):
    """uint8 images (N, H, W, 3) held in memory, e.g. CIFAR-10 and CIFAR-10-C."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, paths: List[str]):
        self.images, self._labels, self._paths = images, np.asarray(labels), paths

    def __len__(self):
        return len(self.images)

    @property
    def labels(self):
        return self._labels

    @property
    def paths(self):
        return self._paths

    def __getitem__(self, i):
        return torch.from_numpy(self.images[i].copy()).permute(2, 0, 1), int(self._labels[i]), i


# ---------------------------------------------------------------- builder

def build_dataset(name: str, cfg: dict) -> Tuple[Dataset, dict]:
    """Return (dataset, info). info has `class_subset` (or None) and anything worth recording."""
    entry = cfg["datasets"][name]
    t = entry["type"]
    info = {"class_subset": None}

    if t in ("imagenet_folder", "imagenet_val_corrupted", "imagenet_val_corrupted_mix"):
        wnids = imagenet_wnids(cfg["datasets"][cfg["imagenet_wnids_from"]]["root"])
        wnid_to_idx = {w: i for i, w in enumerate(wnids)}

    if t == "imagenet_folder":
        samples = list_folder_samples(entry["root"], wnid_to_idx)
        present = sorted({lbl for _, lbl in samples})
        if len(present) < 1000:  # e.g. ImageNet-R: restrict outputs to its 200 classes
            info["class_subset"] = present
        return FolderDataset(entry["root"], samples, imagenet_geometry()), info

    if t == "imagenet_v2":
        samples = list_folder_samples(entry["root"], {str(i): i for i in range(1000)})
        return FolderDataset(entry["root"], samples, imagenet_geometry()), info

    if t == "imagenet_v2_drawn":
        root = cfg["datasets"][entry["base"]]["root"]
        samples = list_folder_samples(root, {str(i): i for i in range(1000)})
        return FolderDataset(root, samples, imagenet_geometry(), drawing=(entry["style"], entry["level"])), info

    if t == "objectnet":  # unpacked by scripts/fetch_new_shifts.py into ImageNet class numbers
        samples = list_folder_samples(entry["root"], {str(i): i for i in range(1000)})
        info["class_subset"] = sorted({lbl for _, lbl in samples})
        # ObjectNet marks its photos with a 1-pixel red border. In this copy the red has spread 3 pixels in.
        return FolderDataset(entry["root"], samples, imagenet_geometry(), border=4), info

    if t == "imagenet_val_corrupted":
        base = cfg["datasets"][entry["base"]]
        base_samples = list_folder_samples(base["root"], wnid_to_idx)
        fam = cfg["families"][entry["family"]]
        splits = stratified_splits([s[1] for s in base_samples], fam["split_sizes"], fam.get("split_seed", 0))
        rng = np.random.RandomState(entry.get("subset_seed", 0))  # same images for every corruption
        chosen = np.sort(rng.choice(splits["test"], size=entry["n"], replace=False))
        info["base_indices"] = chosen.tolist()
        samples = [base_samples[i] for i in chosen]
        return FolderDataset(base["root"], samples, imagenet_geometry(), entry["corruption"],
                             entry["severity"], seed=entry.get("noise_seed", 0)), info

    if t == "imagenet_val_corrupted_mix":
        base = cfg["datasets"][entry["base"]]
        base_samples = list_folder_samples(base["root"], wnid_to_idx)
        fam = cfg["families"][entry["family"]]
        splits = stratified_splits([s[1] for s in base_samples], fam["split_sizes"], fam.get("split_seed", 0))
        combos = [(c, s) for c in entry["corruptions"] for s in entry["severities"]]
        picked = np.random.RandomState(entry.get("mix_seed", 0)).randint(0, len(combos), len(splits["test"]))
        info["base_indices"] = splits["test"].tolist()
        return FolderDataset(base["root"], [base_samples[i] for i in splits["test"]], imagenet_geometry(),
                             [combos[k][0] for k in picked], [combos[k][1] for k in picked],
                             seed=entry.get("noise_seed", 1)), info

    if t == "cifar10":
        from torchvision.datasets import CIFAR10
        ds = CIFAR10(entry["root"], train=entry["train"], download=True)
        split = "train" if entry["train"] else "test"
        return ArrayDataset(ds.data, np.array(ds.targets), [f"cifar10-{split}/{i}" for i in range(len(ds))]), info

    if t == "cifar10c":
        root, s = Path(entry["root"]), entry["severity"]
        images = np.load(root / f"{entry['corruption']}.npy", mmap_mode="r")[(s - 1) * 10000:s * 10000]
        labels = np.load(root / "labels.npy")[(s - 1) * 10000:s * 10000]
        paths = [f"{entry['corruption']}-s{s}/{i}" for i in range(len(labels))]
        return ArrayDataset(np.ascontiguousarray(images), labels, paths), info

    raise ValueError(f"unknown dataset type {t!r} for {name}")
