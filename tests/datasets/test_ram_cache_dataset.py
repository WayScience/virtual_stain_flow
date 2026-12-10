"""Regression tests for the generic RAM cache and native crop/plot integration."""
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from virtual_stain_flow.datasets.base_wrapper_dataset import BaseWrapperDataset
from virtual_stain_flow.datasets.ram_cache_dataset import RAMCacheDataset
from virtual_stain_flow.datasets.ds_engine.crop_generator import (
    generate_center_crops,
    generate_point_centered_crops,
    generate_tile_crops,
)
from virtual_stain_flow.evaluation.visualization_utils import extract_samples_from_dataset


@pytest.fixture
def cache():
    x = torch.arange(3 * 12 * 12, dtype=torch.float32).reshape(3, 1, 12, 12) / 432
    return RAMCacheDataset(x, x.clone(), input_channel_keys=['BF'], target_channel_keys=['ER'])


def test_shared_storage_and_paired_transform(cache):
    def transform(x, y):
        return x.add_(1), y.add_(1)

    view = cache.with_transform(transform)
    assert view.inputs.data_ptr() == cache.inputs.data_ptr()
    before = cache.inputs.clone()
    for x, y in DataLoader(view, batch_size=2):
        torch.testing.assert_close(x, y)
    torch.testing.assert_close(cache.inputs, before)
    torch.testing.assert_close(view[0][0], before[0] + 1)
    torch.testing.assert_close(view.with_transform()[0][0], before[0])


def test_nested_subsets_and_wrappers(cache):
    class IdentityWrapper(BaseWrapperDataset):
        def __getitem__(self, idx):
            return self._dataset[idx]

    subset = Subset(IdentityWrapper(Subset(cache, [2, 0, 1])), [1, 0])
    x, y, raw, coords, inputs, targets = extract_samples_from_dataset(subset, [1, 0])
    np.testing.assert_array_equal(x, cache.inputs[[2, 0]].numpy())
    np.testing.assert_array_equal(x, y)
    assert raw is None and coords is None
    assert inputs == ['BF'] and targets == ['ER']


def test_materialize_selected_pairs_and_dtype():
    x = torch.arange(3 * 16, dtype=torch.float64).reshape(3, 1, 4, 4)
    cache = RAMCacheDataset.from_dataset(TensorDataset(x, x), indices=[2, 0, 2])
    torch.testing.assert_close(cache.inputs, x[[2, 0, 2]])
    assert cache.inputs.dtype == torch.float64
    assert cache.inputs.data_ptr() != x.data_ptr()
    with pytest.raises(ValueError, match='empty'):
        RAMCacheDataset.from_dataset(TensorDataset(x, x), indices=[])


@pytest.mark.parametrize('how,kwargs,count', [
    (generate_center_crops, {'crop_size': 4}, 3),
    (generate_tile_crops, {'crop_size': 4}, 27),
    (generate_point_centered_crops,
     {'crop_size': 4, 'mapping': [{'X': np.array([6]), 'Y': np.array([6])}] * 3}, 3),
])
def test_crop_generators_and_nested_coordinates(cache, how, kwargs, count):
    crops = cache.crop_using(how, **kwargs)
    assert len(crops) == count
    sub = Subset(crops, [len(crops) - 1, 0])
    x, _, raw, coords, *_ = extract_samples_from_dataset(sub, [1, 0])
    for i, (cx, cy, w, h) in enumerate(coords):
        np.testing.assert_array_equal(x[i], raw[i, :, cy:cy+h, cx:cx+w])
    nested = crops.crop({0: [((1, 1), 2, 2)]})
    px, py, _, _ = crops.crop_context(0).coords
    assert nested.crop_context(0).coords == (px + 1, py + 1, 2, 2)
    copied = RAMCacheDataset.from_dataset(sub)
    assert copied.crop_context(0).coords == crops.crop_context(len(crops)-1).coords


def test_native_crop_cache_context(crop_dataset):
    # The repository fixture has multiple crops from the same FOV.
    cache = RAMCacheDataset.from_dataset(Subset(crop_dataset, [1, 0]))
    for i, j in enumerate([1, 0]):
        torch.testing.assert_close(cache[i][0], crop_dataset[j][0])
    x, y, raw, coords, *_ = extract_samples_from_dataset(cache, [0, 1])
    a, b, expected_raw, expected_coords, *_ = extract_samples_from_dataset(crop_dataset, [1, 0])
    np.testing.assert_array_equal(x, a)
    np.testing.assert_array_equal(y, b)
    np.testing.assert_array_equal(raw, expected_raw)
    assert coords == expected_coords
    assert cache.crop_context(0).input_image.data_ptr() == cache.crop_context(1).input_image.data_ptr()
    no_context = RAMCacheDataset.from_dataset(crop_dataset, preserve_crop_context=False)
    assert no_context.crop_context(0) is None


def test_plot_cached_subset(cache, tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    from virtual_stain_flow.evaluation.visualization import plot_predictions_grid_from_model

    class Identity(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, x):
            return x + self.anchor * 0

    for name, dataset in [('pairs', cache), ('crops', cache.crop_using(generate_tile_crops, crop_size=4))]:
        path = tmp_path / f'{name}.png'
        plot_predictions_grid_from_model(
            Identity(), Subset(dataset, [1, 0]), indices=[0, 1], metrics=[torch.nn.L1Loss()],
            device='cpu', save_path=str(path), show_plot=False,
        )
        assert path.stat().st_size > 0
