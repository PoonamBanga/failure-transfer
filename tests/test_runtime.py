"""Device/precision choice, smoke-test subsampling, and the NumPy 2 fix for `fog`."""
import numpy as np
import pytest

from ftransfer.runtime import spread_indices, use_fp16


def test_spread_indices_cover_the_whole_range():
    idx = spread_indices(50000, 512)
    assert len(idx) == 512 and idx[0] == 0 and idx[-1] == 49999
    labels = np.repeat(np.arange(1000), 50)  # class-ordered, like ImageNet val
    assert len(np.unique(labels[idx])) > 400  # the first 512 images would cover only ~10 classes


def test_spread_indices_no_limit():
    assert np.array_equal(spread_indices(10, 0), np.arange(10))
    assert np.array_equal(spread_indices(10, 50), np.arange(10))


def test_precision_choice():
    assert use_fp16("auto", "mps") and use_fp16("auto", "cuda") and not use_fp16("auto", "cpu")
    assert not use_fp16("fp32", "mps")
    with pytest.raises(ValueError):
        use_fp16("fp16", "cpu")


def test_fog_runs_under_numpy2():
    pytest.importorskip("imagecorruptions")
    from ftransfer.data import import_corrupt
    corrupt = import_corrupt()
    img = (np.random.RandomState(0).rand(224, 224, 3) * 255).astype(np.uint8)
    assert corrupt(img, corruption_name="fog", severity=5).shape == img.shape
