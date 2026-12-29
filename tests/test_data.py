"""Checks the image loaders on a fake ImageNet folder tree (1000 WordNet-ID folders, tiny images)."""
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torchvision")
from PIL import Image  # noqa: E402

from ftransfer.config import expand_datasets  # noqa: E402
from ftransfer.data import build_dataset, list_folder_samples  # noqa: E402

WNIDS = [f"n{i:08d}" for i in range(1000)]


def _img(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((300, 400, 3), value, dtype=np.uint8)).save(path)


@pytest.fixture(scope="module")
def fake_cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("imagenet")
    for i, w in enumerate(WNIDS):
        for j in range(2):
            _img(root / "val" / w / f"{j}.JPEG", i % 255)
    for w in WNIDS[::5]:  # an ImageNet-R-like set with 200 classes
        _img(root / "r" / w / "a.jpg", 7)
    for k in range(3):
        _img(root / "v2" / str(k * 100) / "x.jpeg", 9)
    datasets = {
        "imagenet_val": {"type": "imagenet_folder", "root": str(root / "val"), "family": "imagenet", "role": "id"},
        "imagenet_r": {"type": "imagenet_folder", "root": str(root / "r"), "family": "imagenet", "role": "shift"},
        "imagenet_v2": {"type": "imagenet_v2", "root": str(root / "v2"), "family": "imagenet", "role": "shift"},
    }
    return {"imagenet_wnids_from": "imagenet_val", "datasets": expand_datasets(datasets),
            "families": {"imagenet": {"split_sizes": {"fit": 800, "calib": 400, "test": 800}}}}


def test_val_labels_follow_sorted_wnids(fake_cfg):
    ds, info = build_dataset("imagenet_val", fake_cfg)
    assert len(ds) == 2000 and info["class_subset"] is None
    x, label, idx = ds[5]
    assert x.shape == (3, 224, 224) and x.dtype.__str__() == "torch.uint8"
    assert label == 2 and ds.paths[5].startswith(WNIDS[2])


def test_imagenet_r_gets_class_subset(fake_cfg):
    ds, info = build_dataset("imagenet_r", fake_cfg)
    assert info["class_subset"] == list(range(0, 1000, 5))
    assert set(ds.labels.tolist()) == set(info["class_subset"])


def test_imagenet_v2_numeric_folders(fake_cfg):
    ds, _ = build_dataset("imagenet_v2", fake_cfg)
    assert sorted(ds.labels.tolist()) == [0, 100, 200]


def test_objectnet_keeps_its_classes_and_loses_its_border(fake_cfg, tmp_path):
    a = np.full((300, 400, 3), 90, dtype=np.uint8)
    a[:3], a[-3:], a[:, :3], a[:, -3:] = [255, 0, 0], [255, 0, 0], [255, 0, 0], [255, 0, 0]
    for c in ("7", "409"):
        (tmp_path / c).mkdir()
        Image.fromarray(a).save(tmp_path / c / "x.png")
    cfg = {**fake_cfg, "datasets": {"o": {"type": "objectnet", "root": str(tmp_path), "family": "imagenet", "role": "shift"}}}
    ds, info = build_dataset("o", cfg)
    assert info["class_subset"] == [7, 409] and sorted(ds.labels.tolist()) == [7, 409]
    assert (ds[0][0] == 90).all()  # no red left


def test_objectnet_class_list():
    listed = json.loads((Path(__file__).resolve().parents[1] / "configs/objectnet_classes.json").read_text())
    ids = list(listed["classes"].values())
    assert len(ids) == len(set(ids)) == 104 and len(listed["left_out"]) == 9
    assert all(0 <= i < 1000 for i in ids)


def test_corrupted_mix_covers_every_test_photo_once(fake_cfg):
    from ftransfer.data import stratified_splits
    cfg = {**fake_cfg, "datasets": {**fake_cfg["datasets"], "mix": {
        "type": "imagenet_val_corrupted_mix", "base": "imagenet_val", "family": "imagenet", "role": "matched",
        "corruptions": ["brightness", "contrast"], "severities": [3, 5]}}}
    ds, info = build_dataset("mix", cfg)
    clean, _ = build_dataset("imagenet_val", cfg)
    test = stratified_splits(clean.labels, cfg["families"]["imagenet"]["split_sizes"], 0)["test"]
    assert info["base_indices"] == test.tolist() and ds.paths == [clean.paths[i] for i in test]
    assert set(zip(ds.corruption, ds.severity)) == {(c, s) for c in ("brightness", "contrast") for s in (3, 5)}
    x, label, _ = ds[100]
    assert x.shape == (3, 224, 224) and label == clean.labels[test[100]] and not (x == clean[test[100]][0]).all()


def test_hidden_folders_are_skipped_but_unknown_classes_still_fail(tmp_path):
    _img(tmp_path / "n1" / "a.JPEG", 1)
    (tmp_path / ".done").mkdir()  # left by scripts/fetch_train_subset.py
    assert list_folder_samples(tmp_path, {"n1": 0}) == [("n1/a.JPEG", 0)]
    (tmp_path / "n2").mkdir()
    with pytest.raises(KeyError):
        list_folder_samples(tmp_path, {"n1": 0})


def _photo(seed=0, size=224):
    rng = np.random.RandomState(seed)
    small = rng.randint(0, 256, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((size, size), Image.NEAREST)  # sharp edges, so there are lines to find


@pytest.mark.parametrize("style,level", [("cartoon", 12), ("lines", 0.7), ("lines", 1.4), ("lines", 2.8)])
def test_drawings(style, level):
    from ftransfer.data import draw_pil
    a, b = (np.asarray(draw_pil(_photo(), style, level)) for _ in range(2))
    assert a.shape == (224, 224, 3) and a.dtype == np.uint8 and (a == b).all()
    assert not (a == np.asarray(_photo())).all()
    if style == "lines":
        assert (a[..., 0] == a[..., 1]).all() and (a[..., 0] == a[..., 2]).all() and 0 < (a < 128).mean() < 0.9
    else:
        assert len(np.unique(a.reshape(-1, 3), axis=0)) > 2 and not (a[..., 0] == a[..., 1]).all()


def test_unknown_drawing_style():
    from ftransfer.data import draw_pil
    with pytest.raises(ValueError):
        draw_pil(_photo(), "oil", 1)


def test_drawn_set_uses_the_v2_photos(fake_cfg):
    from ftransfer.data import draw_pil
    cfg = {**fake_cfg, "datasets": {**fake_cfg["datasets"], "drawn": {
        "type": "imagenet_v2_drawn", "base": "imagenet_v2", "style": "lines", "level": 1.4, "family": "imagenet", "role": "shift", "kind": "drawn"}}}
    v2, _ = build_dataset("imagenet_v2", cfg)
    ds, info = build_dataset("drawn", cfg)
    assert ds.paths == v2.paths and (ds.labels == v2.labels).all() and info["class_subset"] is None
    photo = Image.fromarray(v2[1][0].permute(1, 2, 0).numpy())  # drawn after the crop and resize
    assert (ds[1][0].permute(1, 2, 0).numpy() == np.asarray(draw_pil(photo, "lines", 1.4))).all()


def test_example_config_has_the_drawn_sets_for_testing_only():
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/experiment.example.json").read_text())
    drawn = {k: v for k, v in cfg["datasets"].items() if v["type"] == "imagenet_v2_drawn"}
    assert {(v["style"], v["level"]) for v in drawn.values()} == {("cartoon", 12), ("lines", 0.7), ("lines", 1.4), ("lines", 2.8)}
    assert all(v["base"] == "imagenet_v2" and v["role"] == "shift" and v["kind"] == "drawn" for v in drawn.values())
    assert {"regnety032_v1", "regnety032_v2"} <= set(cfg["models"]) - set(cfg["families"]["imagenet"]["models"])


def test_torchvision_model_returns_logits_and_features():
    import torch
    from ftransfer.models import build_model
    model = build_model({"type": "torchvision", "name": "regnet_y_3_2gf", "weights": None})
    with torch.no_grad():
        logits, feats = model(torch.randint(0, 256, (2, 3, 224, 224), dtype=torch.uint8))
    assert logits.shape == (2, 1000) and feats.shape == (2, 1512)
    assert torch.allclose(model.fc(feats), logits)
