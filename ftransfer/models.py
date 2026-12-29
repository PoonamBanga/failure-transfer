"""Model wrappers. Each takes a uint8 image batch and returns (logits, penultimate features).

Model specs come from the config, for example:
    "resnet50": {"type": "timm", "name": "resnet50.tv2_in1k"}
    "vit_b16":  {"type": "timm", "name": "vit_base_patch16_224.augreg2_in21k_ft_in1k"}
    "regnety032_v2": {"type": "torchvision", "name": "regnet_y_3_2gf", "weights": "IMAGENET1K_V2"},
    "clip_b32": {"type": "open_clip", "arch": "ViT-B-32-quickgelu", "pretrained": "openai"}
    "resnet18_sn_seed0": {"type": "ddu_checkpoint", "path": ".../final.pt"}
Record the exact timm/open_clip versions you used in the paper.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)  # must match ddu-reproduction/ddu/data.py (official DDU values)


class FeatureModel(nn.Module):
    def __init__(self, mean: Sequence[float], std: Sequence[float]):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def normalise(self, x_uint8: torch.Tensor) -> torch.Tensor:
        return (x_uint8.float() / 255.0 - self.mean) / self.std

    def forward(self, x_uint8: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


class TimmModel(FeatureModel):
    def __init__(self, name: str):
        import timm
        net = timm.create_model(name, pretrained=True).eval()
        data_cfg = timm.data.resolve_data_config({}, model=net)
        super().__init__(data_cfg["mean"], data_cfg["std"])
        self.net = net

    def forward(self, x_uint8):
        tokens = self.net.forward_features(self.normalise(x_uint8))
        feats = self.net.forward_head(tokens, pre_logits=True)
        return self.net.get_classifier()(feats), feats


class TorchvisionModel(FeatureModel):
    """A torchvision classifier that ends in `fc`, for weights that timm doesn't have."""

    def __init__(self, name: str, weights: str = None):
        import torchvision
        super().__init__(IMAGENET_MEAN, IMAGENET_STD)
        net = torchvision.models.get_model(name, weights=weights).eval()
        self.fc, net.fc = net.fc, nn.Identity()
        self.net = net

    def forward(self, x_uint8):
        feats = self.net(self.normalise(x_uint8))
        return self.fc(feats), feats


def imagenet_class_names() -> List[str]:
    from torchvision.models import ResNet50_Weights
    return list(ResNet50_Weights.IMAGENET1K_V1.meta["categories"])


class ClipZeroShot(FeatureModel):
    """Zero-shot CLIP. Logits are scaled cosine similarities to text prompts; features are
    the (unnormalised) image embeddings. Uses torchvision's ImageNet class names, which
    contain a few duplicates (e.g. two 'crane's). CLIP's curated names and 80-prompt
    ensemble give higher accuracy. Report which you used."""

    def __init__(self, arch: str, pretrained: str, templates: Sequence[str] = ("a photo of a {}.",)):
        import open_clip
        super().__init__(CLIP_MEAN, CLIP_STD)
        self.net, _, _ = open_clip.create_model_and_transforms(arch, pretrained=pretrained)
        self.net.eval()
        tokenizer = open_clip.get_tokenizer(arch)
        with torch.no_grad():
            per_class = []
            for name in imagenet_class_names():
                emb = self.net.encode_text(tokenizer([t.format(name) for t in templates]))
                per_class.append(F.normalize(F.normalize(emb, dim=-1).mean(0), dim=-1))
        self.register_buffer("text", torch.stack(per_class))

    def forward(self, x_uint8):
        feats = self.net.encode_image(self.normalise(x_uint8))
        logits = self.net.logit_scale.exp() * F.normalize(feats, dim=-1) @ self.text.t().to(feats.dtype)
        return logits, feats


class DDUCheckpoint(FeatureModel):
    """CIFAR-10 ResNet-18 trained in Project 3 (pip install -e ../ddu-reproduction)."""

    def __init__(self, path: str):
        from ddu.utils import load_model_from_checkpoint
        super().__init__(CIFAR10_MEAN, CIFAR10_STD)
        self.net = load_model_from_checkpoint(path, "cpu")

    def forward(self, x_uint8):
        feats = self.net.features(self.normalise(x_uint8))
        return self.net.fc(feats), feats


def build_model(spec: dict) -> FeatureModel:
    t = spec["type"]
    if t == "timm":
        return TimmModel(spec["name"])
    if t == "torchvision":
        return TorchvisionModel(spec["name"], spec.get("weights"))
    if t == "open_clip":
        return ClipZeroShot(spec["arch"], spec["pretrained"], spec.get("templates", ("a photo of a {}.",)))
    if t == "ddu_checkpoint":
        return DDUCheckpoint(spec["path"])
    raise ValueError(f"unknown model type {t!r}")
