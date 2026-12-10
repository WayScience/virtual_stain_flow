"""Eager CPU cache for aligned channel-first image pairs.
"""
from dataclasses import dataclass
from typing import Callable, Optional

import torch
from torch.utils.data import Dataset, Subset


@dataclass(frozen=True)
class CropContext:
    """Original image pair and crop (x, y, width, height) in its coordinates."""
    input_image: torch.Tensor
    target_image: torch.Tensor
    coords: tuple[int, int, int, int]


def resolve_dataset_index(dataset: torch.utils.data.Dataset, index: int) -> tuple[torch.utils.data.Dataset, int]:
    """Resolve index-preserving VSF wrappers and PyTorch subsets in any order."""
    from .base_wrapper_dataset import BaseWrapperDataset
    while True:
        if isinstance(dataset, Subset):
            index = int(dataset.indices[index])
            dataset = dataset.dataset
        elif isinstance(dataset, BaseWrapperDataset):
            dataset = dataset._dataset
        else:
            return dataset, int(index)


def crop_context_after_access(dataset: torch.utils.data.Dataset, index: int) -> CropContext | None:
    """Get context after dataset[index] was accessed (native crops are stateful)."""
    from .crop_dataset import CropImageDataset
    leaf, index = resolve_dataset_index(dataset, index)
    if isinstance(leaf, RAMCacheDataset):
        return leaf.crop_context(index)
    if isinstance(leaf, CropImageDataset):
        crop = leaf.crop_info
        if crop is None or leaf.original_input_image is None or leaf.original_target_image is None:
            raise RuntimeError('Crop metadata was not populated after dataset access')
        return CropContext(torch.as_tensor(leaf.original_input_image),
                           torch.as_tensor(leaf.original_target_image),
                           (crop.x, crop.y, crop.width, crop.height))
    return None


def _channel_names(names: list[str] | str | None, count: int, prefix: str) -> list[str]:
    """Resolve channel names for a given count and prefix."""
    names = [names] if isinstance(names, str) else list(names) if names is not None else [f'{prefix}{i}' for i in range(count)]
    if len(names) != count:
        raise ValueError(f'Expected {count} {prefix} channel names, got {len(names)}')
    return names


class RAMCacheDataset(Dataset):
    """
    CPU tensors (N,C,H,W), with optional per-access paired transform.
    """
    def __init__(
        self, 
        inputs: torch.Tensor, 
        targets: torch.Tensor, 
        *, 
        input_channel_keys: Optional[list[str]] = None,
        target_channel_keys: Optional[list[str]] = None, 
        transform: Optional[Callable] = None,
        crop_contexts: Optional[list[CropContext]] = None
    ):
        """
        Initialize a RAMCacheDataset with input and target tensors.

        :param inputs: Input tensor of shape (N, C, H, W).
        :param targets: Target tensor of shape (N, C, H, W).
        :param input_channel_keys: Names of input channels.
        :param target_channel_keys: Names of target channels.
        :param transform: Transform to apply per access.
        :param crop_contexts: Crop contexts for each sample.
        """
        self.inputs = torch.as_tensor(inputs).detach().cpu()
        self.targets = torch.as_tensor(targets).detach().cpu()
        if (self.inputs.ndim != 4 or self.targets.ndim != 4 or not len(self.inputs)
                or len(self.inputs) != len(self.targets)
                or self.inputs.shape[-2:] != self.targets.shape[-2:]):
            raise ValueError('Expected nonempty aligned input/target tensors (N,C,H,W)')
        self.input_channel_keys = _channel_names(input_channel_keys, self.inputs.shape[1], 'input')
        self.target_channel_keys = _channel_names(target_channel_keys, self.targets.shape[1], 'target')
        self.transform = transform
        self._contexts = None if crop_contexts is None else tuple(crop_contexts)
        if self._contexts is not None and len(self._contexts) != len(self):
            raise ValueError('One crop context per sample is required')

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index: int):
        x, y = self.inputs[index], self.targets[index]
        if self.transform is not None:
            x, y = self.transform(x.clone(), y.clone())
        return x.contiguous(), y.contiguous()

    def crop_context(self, index: int):
        return None if self._contexts is None else self._contexts[index]

    def with_transform(self, transform: Callable | None = None):
        """A new view with the same cache storage (e.g. unaugmented previews)."""
        return type(self)(self.inputs, self.targets, input_channel_keys=self.input_channel_keys,
                          target_channel_keys=self.target_channel_keys, transform=transform,
                          crop_contexts=self._contexts)

    @classmethod
    def from_dataset(
        cls, 
        dataset: torch.utils.data.Dataset, 
        *, 
        indices: list[int] | None = None, 
        transform: Callable | None = None,
        input_channel_keys: list[str] | None = None, 
        target_channel_keys: list[str] | None = None, 
        preserve_crop_context: bool = True
    ):
        """
        Cache a dataset into RAM for faster access.

        :param dataset: Source dataset to cache.
        :param indices: Indices of samples to cache.
        :param transform: Transform to apply per access.
        :param input_channel_keys: Names of input channels.
        :param target_channel_keys: Names of target channels.
        :param preserve_crop_context: Whether to preserve crop contexts.
        :return: A new RAMCacheDataset instance.
        """
        indices = list(range(len(dataset))) if indices is None else list(indices)
        if not indices:
            raise ValueError('Cannot cache an empty dataset')
        leaf, _ = resolve_dataset_index(dataset, indices[0])
        inputs = targets = None
        contexts, raw_cache = [], {}
        from .crop_dataset import CropImageDataset
        for pos, index in enumerate(indices):
            x, y = (torch.as_tensor(a).detach().cpu() for a in dataset[index])
            if x.ndim != 3 or y.ndim != 3:
                raise ValueError('Cache samples must be channel-first (C,H,W)')
            if inputs is None:
                inputs = torch.empty((len(indices), *x.shape), dtype=x.dtype)
                targets = torch.empty((len(indices), *y.shape), dtype=y.dtype)
            if x.shape != inputs.shape[1:] or y.shape != targets.shape[1:] or x.dtype != inputs.dtype or y.dtype != targets.dtype:
                raise ValueError('Cache requires fixed shapes and dtypes within each channel group')
            inputs[pos].copy_(x)
            targets[pos].copy_(y)
            if preserve_crop_context:
                context = crop_context_after_access(dataset, index)
                if context is not None and isinstance(leaf, CropImageDataset):
                    key = leaf.crop_info.manifest_idx
                    if key not in raw_cache:
                        raw_cache[key] = (context.input_image.clone(), context.target_image.clone())
                    context = CropContext(*raw_cache[key], context.coords)
                contexts.append(context)
        return cls(inputs, targets, transform=transform,
                   input_channel_keys=input_channel_keys if input_channel_keys is not None else getattr(leaf, 'input_channel_keys', None),
                   target_channel_keys=target_channel_keys if target_channel_keys is not None else getattr(leaf, 'target_channel_keys', None),
                   crop_contexts=contexts if any(c is not None for c in contexts) else None)

    def get_image_dimensions(self, index: int, channels: list[str]) -> tuple[tuple[int, int], ...]:
        """Width/height pairs for the native VSF crop generators."""
        if not 0 <= index < len(self):
            raise IndexError(index)
        known = set(self.input_channel_keys + self.target_channel_keys)
        if not set(channels) <= known:
            raise ValueError('Unknown channel in crop request')
        h, w = self.inputs.shape[-2:]
        return tuple((w, h) for _ in channels)

    def crop(self, crop_specs: dict[int, list[tuple[tuple[int,int], int, int]]], *, transform: Callable | None = None):
        """Materialize VSF CropMap crops from unaugmented RAM images.

        Keep references to parent FOVs for visualization; nested crop coordinates
        remain in the original FOV coordinate system. Crops must have fixed size.
        """
        xs, ys, contexts = [], [], []
        H, W = self.inputs.shape[-2:]
        for index, specs in crop_specs.items():
            if not 0 <= index < len(self):
                raise IndexError(index)
            for (x, y), w, h in specs:
                if min(x, y) < 0 or min(w, h) <= 0 or x+w > W or y+h > H:
                    raise ValueError(f'Crop {(x,y,w,h)} outside image {(W,H)}')
                xs.append(self.inputs[index, :, y:y+h, x:x+w])
                ys.append(self.targets[index, :, y:y+h, x:x+w])
                parent = self.crop_context(index)
                if parent is None:
                    contexts.append(CropContext(self.inputs[index], self.targets[index], (x,y,w,h)))
                else:
                    px, py, pw, ph = parent.coords
                    if (pw, ph) != (W, H):
                        raise ValueError("Cannot map nested crops through a spatially resized source crop")
                    contexts.append(CropContext(parent.input_image, parent.target_image, (px+x,py+y,w,h)))
        if not xs or len({tuple(x.shape) for x in xs}) != 1:
            raise ValueError('Expected nonempty, fixed-size crop specifications')
        return type(self)(torch.stack(xs), torch.stack(ys), input_channel_keys=self.input_channel_keys,
                          target_channel_keys=self.target_channel_keys, transform=transform, crop_contexts=contexts)

    def crop_using(self, how: Callable, *, transform: Callable | None = None, **kwargs):
        """Apply a native center, tile or point-centered crop generator in RAM."""
        return self.crop(how(dataset=self, **kwargs), transform=transform)


def sample_dimensions(dataset: torch.utils.data.Dataset, index: int, channels: list[str]) -> tuple[int, int]:
    """Helper to get image dimensions from RAM or file-backed datasets."""
    if isinstance(dataset, RAMCacheDataset):
        return dataset.get_image_dimensions(index, channels)
    return dataset.file_state.manifest.get_image_dimensions(index, channels=channels)
