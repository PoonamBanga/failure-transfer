"""Where step 1 runs: device and precision choice, plus smoke-test subsampling.

The same code runs on an Apple-silicon Mac (MPS), an NVIDIA GPU (CUDA: Kaggle, Colab)
or the CPU, so there is only one version of the pipeline to maintain.
"""
from __future__ import annotations

import numpy as np


def resolve_device(name: str = "auto"):
    """'auto' picks CUDA, then Apple MPS, then CPU."""
    import torch
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available (needs Apple silicon and a PyTorch build with MPS)")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but no NVIDIA GPU is visible")
    return torch.device(name)


def use_fp16(precision: str, device_type: str) -> bool:
    """'auto' = fp16 autocast on a GPU (CUDA or MPS), fp32 on CPU."""
    if precision == "fp32":
        return False
    if precision == "fp16":
        if device_type == "cpu":
            raise ValueError("fp16 autocast is only supported here on cuda or mps")
        return True
    if precision == "auto":
        return device_type in ("cuda", "mps")
    raise ValueError(precision)


def spread_indices(n: int, limit: int) -> np.ndarray:
    """`limit` indices spread evenly over 0..n-1. Datasets are stored in class order, so taking
    the first N images would cover only a handful of classes; this covers most of them."""
    if limit <= 0 or limit >= n:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, limit).round().astype(int))
