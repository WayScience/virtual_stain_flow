"""Backend-specific contracts for HuggingFaceImageDataset."""

from io import BytesIO

import numpy as np
import pytest
import torch
from datasets import Dataset, Features, Image, Value
from PIL import Image as PILImage

from virtual_stain_flow.datasets import HuggingFaceImageDataset
from virtual_stain_flow.transforms.normalizations import MaxScaleNormalize


def embedded_tiff(array):
    buffer = BytesIO()
    PILImage.fromarray(array).save(buffer, format="TIFF")
    return {"bytes": buffer.getvalue(), "path": None}


@pytest.fixture
def hf_source():
    # Negative, fractional and >uint16 values detect lossy image conversion.
    plane = np.array([[-3.5, 0, 1.25], [4095.75, 65535, 70000.5]], dtype=np.float32)
    mask = np.array([[0, 1, 257], [4095, 7, 65535]], dtype=np.uint16)
    planes = {
        "bf": np.stack([plane + i * 100 for i in range(3)]),
        "dna": np.stack([plane * 2 + i * 10 for i in range(3)]),
        "mask": np.stack([mask] * 3),
        "unused": np.stack([plane + 12345] * 3),
    }
    # Distinct mask values let us detect incorrect row selection without overflow.
    planes["mask"][:, 0, 0] = np.arange(3, dtype=np.uint16)
    data = {key: [embedded_tiff(row) for row in values] for key, values in planes.items()}
    data.update(tile_id=["tile-2", "tile-0", "tile-1"], plate=[7, 8, 9])
    features = Features({**{key: Image() for key in planes},
                         "tile_id": Value("string"), "plate": Value("int64")})
    return Dataset.from_dict(data, features=features), planes


@pytest.fixture
def adapter(hf_source):
    source, _ = hf_source
    return HuggingFaceImageDataset(
        source, image_columns=["bf", "dna", "unused"], mask_columns=["mask"],
        input_channel_keys="bf", target_channel_keys="dna",
    )


def test_raw_images(adapter, hf_source):
    _, planes = hf_source
    adapter.input_channel_keys = ["dna", "bf", "bf"]
    adapter.target_channel_keys = ["bf", "dna"]
    assert len(adapter) == 3
    inputs, targets = adapter.get_raw_item(-1)
    expected = np.stack([planes[key][-1] for key in ("dna", "bf", "bf")])
    np.testing.assert_array_equal(inputs, expected)
    np.testing.assert_array_equal(targets, expected[[1, 0]])
    assert inputs.dtype == targets.dtype == np.float32
    assert adapter.index_state.last == 2
    inputs[1] = -999
    np.testing.assert_array_equal(inputs[2], expected[2])
    np.testing.assert_array_equal(targets[0], expected[1])
    targets[:] = -888
    fresh_inputs, fresh_targets = adapter.get_raw_item(2)
    np.testing.assert_array_equal(fresh_inputs, expected)
    np.testing.assert_array_equal(fresh_targets, expected[[1, 0]])


def test_inherited_transforms(adapter, hf_source):
    """
    Ensures that the adapter correctly applies inherited and specific
        transforms to input and target images instead of losing them and
        returning everything raw. This is intended behavior for all dataset
        implementations in this repo.
    """
    _, planes = hf_source
    for actual, key in zip(adapter[0], ("bf", "dna")):
        torch.testing.assert_close(actual, torch.from_numpy(planes[key][0:1]), rtol=0, atol=0)
    adapter.transforms = [MaxScaleNormalize(100000)]
    adapter.input_transforms = [MaxScaleNormalize(2)]
    adapter.target_transforms = [MaxScaleNormalize(4)]
    for actual, key, scale in zip(adapter[0], ("bf", "dna"), (2, 4)):
        expected = np.clip(planes[key][0:1] / 100000, 0, 1) / scale
        assert actual.dtype == torch.float32
        np.testing.assert_array_equal(actual.numpy(), expected)
    for actual, key in zip(adapter.get_raw_item(0), ("bf", "dna")):
        np.testing.assert_array_equal(actual, planes[key][0:1])

@pytest.mark.parametrize("settings, message", [
    ({"image_columns": "bf"}, "image_columns"),
    ({"image_columns": []}, "image_columns"),
    ({"image_columns": [" "]}, "image_columns"),
    ({"mask_columns": ["bf"]}, "distinct"),
    ({"image_columns": ["missing"]}, "missing image/mask columns"),
    ({"input_channel_keys": "tile_id"}, "not a declared"),
    ({"target_channel_keys": [7]}, "channel_keys"),
])
def test_invalid_columns(hf_source, settings, message):
    source, _ = hf_source
    options = dict(image_columns=["bf", "dna"], input_channel_keys="bf", target_channel_keys="dna")
    with pytest.raises(ValueError, match=message):
        HuggingFaceImageDataset(source, **(options | settings))
