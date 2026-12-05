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


@pytest.mark.parametrize("method, coordinates", [
    ("center_crop", [(4, 2)]),
    ("tile", [(1, 1), (4, 1), (7, 1), (1, 4), (4, 4), (7, 4)]),
])
def test_native_crops(method, coordinates):
    plane = np.arange(88, dtype=np.float32).reshape(8, 11)
    source = Dataset.from_dict({
        "bf": [embedded_tiff(plane), embedded_tiff(plane + 100)],
        "dna": [embedded_tiff(plane * 2), embedded_tiff((plane + 100) * 2)],
        "mask": [embedded_tiff(plane.astype(np.uint16))] * 2,
        "tile_id": ["a", "b"],
    }, features=Features({"bf": Image(), "dna": Image(), "mask": Image(),
                          "tile_id": Value("string")}))
    original = HuggingFaceImageDataset(
        source, image_columns=["bf", "dna"], mask_columns=["mask"],
        input_channel_keys="bf", target_channel_keys="dna",
        transforms=[MaxScaleNormalize(1000)],
    )
    original.get_raw_item(1)
    view = getattr(original, method)(3)
    assert original.index_state.last == 1
    assert view.index_state.last is None
    assert view.indices == [0] * len(coordinates) + [1] * len(coordinates)
    assert view.metadata.tile_id.tolist() == ["a"] * len(coordinates) + ["b"] * len(coordinates)
    for i, (x, y) in enumerate(coordinates * 2):
        expected = (plane + (100 if i >= len(coordinates) else 0))[None, y:y + 3, x:x + 3]
        inputs, targets = view.get_raw_item(i)
        np.testing.assert_array_equal(inputs, expected)
        np.testing.assert_array_equal(targets, expected * 2)
        np.testing.assert_array_equal(view.get_masks(), plane[None, y:y + 3, x:x + 3])
        np.testing.assert_array_equal(view[i][0].numpy(), expected / 1000)
    subset = view.subset([len(view) - 1, 0])
    assert subset.index_state.last is None
    assert subset.indices == [1, 0]
    nested = subset.center_crop(1)
    for i in range(2):
        np.testing.assert_array_equal(nested.get_raw_item(i)[0], subset.get_raw_item(i)[0][:, 1:2, 1:2])
        np.testing.assert_array_equal(nested.get_masks(i), subset.get_masks(i)[:, 1:2, 1:2])
    assert original.get_raw_item(0)[0].shape == (1, 8, 11)


@pytest.mark.parametrize("method", ["center_crop", "tile"])
@pytest.mark.parametrize("size", [0, -1, True, 1.5, 4])
def test_invalid_crop_size(adapter, method, size):
    with pytest.raises(ValueError):
        getattr(adapter, method)(size)
