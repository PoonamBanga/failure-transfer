"""find_roots on a fake /kaggle/input tree shaped like the recommended Kaggle datasets."""
from ftransfer.kaggle_paths import find_roots

WNIDS = [f"n{i:08d}" for i in range(1000)]


def _mk(root, rel, n_dirs, names, files=("a.jpg",)):
    base = root / rel
    for d in names[:n_dirs]:
        (base / d).mkdir(parents=True, exist_ok=True)
        for f in files:
            (base / d / f).touch()
    return base


def test_finds_each_dataset_and_ignores_decoys(tmp_path):
    inp = tmp_path / "input"
    _mk(inp, "imagenet-validation-dataset/imagenet_validation", 1000, WNIDS)
    v2 = "imagenet-v2-test/Data/downloads/extracted/TAR_GZ.hugg.co_xyz.tar.gz/imagenetv2-matched-frequency-format-val"
    _mk(inp, v2, 1000, [str(i) for i in range(1000)])
    (inp / "imagenet-v2-test/Data/imagenet_0.jpeg").touch()  # shrunk unlabelled decoy
    _mk(inp, "imagenet-r/imagenet-r", 200, WNIDS[::5])
    _mk(inp, "imagenetsketch/sketch", 1000, WNIDS)
    _mk(inp, "imagenetsketch/imagenet-sketch/sketch", 1000, WNIDS)  # duplicate copy
    c = inp / "cifar-10-c/CIFAR-10-C"
    c.mkdir(parents=True)
    (c / "labels.npy").touch()
    (c / "gaussian_noise.npy").touch()

    roots = find_roots(str(inp))
    assert roots["imagenet_val"].endswith("imagenet-validation-dataset/imagenet_validation")
    assert roots["imagenet_v2"].endswith("imagenetv2-matched-frequency-format-val")
    assert roots["imagenet_r"].endswith("imagenet-r/imagenet-r")
    assert roots["imagenet_sketch"].endswith("imagenetsketch/sketch")  # the shorter of the two copies
    assert roots["cifar10c"].endswith("CIFAR-10-C")


def test_missing_dataset_is_none(tmp_path):
    assert find_roots(str(tmp_path))["imagenet_val"] is None
