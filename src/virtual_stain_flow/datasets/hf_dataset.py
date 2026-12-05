"""A small, map-style Hugging Face backend for paired image datasets."""

from collections.abc import Sequence
from numbers import Integral
from typing import Optional, Union

import numpy as np
import pandas as pd
from datasets import Dataset

from .base_dataset import BaseImageDataset
from .ds_engine.crop_generators.center import _compute_center_crop
from .ds_engine.crop_generators.tile import _compute_centered_tile_crops
from .ds_engine.manifest import IndexState
from ..transforms.base_transform import LoggableTransform


class HuggingFaceImageDataset(BaseImageDataset):
    """
    Adapt HF dataset to BaseImageDataset interface.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        image_columns: Sequence[str],
        mask_columns: Sequence[str] = (),
        input_channel_keys: Optional[Union[str, Sequence[str]]] = None,
        target_channel_keys: Optional[Union[str, Sequence[str]]] = None,
        transforms: Optional[Sequence[LoggableTransform]] = None,
        input_transforms: Optional[Sequence[LoggableTransform]] = None,
        target_transforms: Optional[Sequence[LoggableTransform]] = None,
    ) -> None:
        """
        Initialize the Hugging Face image dataset wrapper.

        :param dataset: Hugging Face Dataset object representing the image dataset.
        :param image_columns: Sequence of column names containing image data.
        :param mask_columns: Sequence of column names containing mask data.
        :param input_channel_keys: Optional sequence of input channel keys.
        :param target_channel_keys: Optional sequence of target channel keys.
        :param transforms: Optional sequence of transforms applied to both input and target.
        :param input_transforms: Optional sequence of transforms applied to input only.
        :param target_transforms: Optional sequence of transforms applied to target only.        
        """
        if not isinstance(dataset, Dataset):
            raise TypeError("Select one map-style HF Dataset split, e.g. ds['train']; streaming is unsupported.")
        self.channel_names = self._column_names(image_columns, "image_columns")
        self.mask_names = self._column_names(mask_columns, "mask_columns", allow_empty=True)
        names = self.channel_names + self.mask_names
        if len(set(names)) != len(names):
            raise ValueError("Image and mask column names must be distinct.")
        missing = set(names) - set(dataset.column_names)
        if missing:
            raise ValueError(f"HF dataset is missing image/mask columns: {sorted(missing)}")
        self._dataset = dataset.with_format(None)
        self._indices = range(len(dataset))
        self._crops: Optional[list[tuple[int, int, int, int]]] = None
        self.index_state = IndexState()
        self.input_channel_keys = input_channel_keys
        self.target_channel_keys = target_channel_keys
        self.transforms = list(self._normalize_transforms(transforms, "transforms"))
        self.input_transforms = list(self._normalize_transforms(input_transforms, "input_transforms"))
        self.target_transforms = list(self._normalize_transforms(target_transforms, "target_transforms"))

    @staticmethod
    def _column_names(value, name: str, *, allow_empty: bool = False) -> list[str]:
        if (isinstance(value, (str, bytes)) or not isinstance(value, Sequence)
                or (not value and not allow_empty)
                or any(not isinstance(key, str) or not key.strip() for key in value)):
            raise ValueError(f"{name} must be a sequence of nonempty column names.")
        return list(value)

    def _validate_channel_keys(self, channel_keys):
        if channel_keys is None:
            return []
        keys = [channel_keys] if isinstance(channel_keys, str) else channel_keys
        keys = self._column_names(keys, "channel_keys", allow_empty=True)
        for key in keys:
            if key not in self.channel_names + self.mask_names:
                raise ValueError(f"Channel key {key!r} is not a declared image or mask column.")
        return keys

    def __len__(self) -> int:
        return len(self._indices)

    def _position(self, idx: int) -> int:
        if isinstance(idx, (bool, np.bool_)) or not isinstance(idx, Integral):
            raise TypeError("Sample index must be an integer (not bool).")
        idx = int(idx)
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError("Sample index out of range.")
        return idx

    @property
    def indices(self) -> list[int]:
        """Source row positions in view order; tiling repeats rows, returned as a copy."""
        return list(self._indices)

    @property
    def metadata(self) -> pd.DataFrame:
        """All non-image columns, in current view order; never decode images."""
        columns = [key for key in self._dataset.column_names
                   if key not in self.channel_names + self.mask_names]
        if not columns:
            return pd.DataFrame(index=pd.RangeIndex(len(self)))
        return self._dataset.select_columns(columns).select(self._indices).to_pandas()

    def get_metadata(self, idx: Optional[int] = None) -> pd.Series:
        """Return metadata for a position or the last successfully read sample."""
        idx = self._last_or_position(idx)
        columns = [key for key in self._dataset.column_names
                   if key not in self.channel_names + self.mask_names]
        row = self._dataset.select_columns(columns)[self._indices[idx]] if columns else {}
        return pd.Series(row, name=row.get("tile_id", idx)).copy()

    def _last_or_position(self, idx: Optional[int]) -> int:
        if idx is None:
            idx = self.index_state.last
        if idx is None:
            raise ValueError("No sample accessed yet; provide idx explicitly.")
        return self._position(idx)

    def _read_planes(self, idx: int, keys: Sequence[str]) -> dict[str, np.ndarray]:
        keys = list(dict.fromkeys(keys))
        row = self._dataset.select_columns(keys)[self._indices[idx]]
        planes = {key: np.asarray(row[key]) for key in keys}
        for key, plane in planes.items():
            if plane.ndim != 2 or 0 in plane.shape or plane.dtype.kind not in "buif":
                raise ValueError(f"Column {key!r} must decode to a nonempty numeric HxW plane; got {plane.shape}, {plane.dtype}.")
        if len({plane.shape for plane in planes.values()}) > 1:
            raise ValueError("Spatial shape mismatch between requested image/mask planes.")
        if self._crops is not None:
            x, y, width, height = self._crops[idx]
            for key, plane in planes.items():
                if y + height > plane.shape[0] or x + width > plane.shape[1]:
                    raise ValueError(f"Crop exceeds image bounds for column {key!r}.")
                planes[key] = plane[y:y + height, x:x + width]
        return planes

    def get_raw_item(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Decode only requested input/target columns, with no scaling."""
        idx = self._position(idx)
        inputs, targets = self.input_channel_keys, self.target_channel_keys
        if not inputs or not targets:
            raise ValueError("Set input_channel_keys and target_channel_keys before reading samples.")
        planes = self._read_planes(idx, [*inputs, *targets])
        result = (np.stack([planes[key] for key in inputs]),
                  np.stack([planes[key] for key in targets]))
        self.index_state.update(idx)
        return result

    def get_masks(
        self, idx: Optional[int] = None,
        mask_keys: Optional[Union[str, Sequence[str]]] = None,
    ) -> np.ndarray:
        """Read raw mask labels without transforms or changing active state."""
        idx = self._last_or_position(idx)
        keys = self.mask_names if mask_keys is None else self._validate_channel_keys(mask_keys)
        if not keys or any(key not in self.mask_names for key in keys):
            raise ValueError("Select at least one declared mask column.")
        planes = self._read_planes(idx, keys)
        return np.stack([planes[key] for key in keys])

    def subset(self, indices: Sequence[int]) -> "HuggingFaceImageDataset":
        """Select unique current-view positions, keeping source storage shared."""
        if isinstance(indices, (str, bytes)) or not isinstance(indices, (Sequence, np.ndarray, pd.Index)):
            raise ValueError("indices must be a one-dimensional integer sequence.")
        if isinstance(indices, np.ndarray) and indices.ndim != 1:
            raise ValueError("indices must be one-dimensional.")
        values = list(indices)
        if not values or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) for i in values):
            raise ValueError("indices must be a nonempty integer sequence (not bool).")
        if any(i < 0 or i >= len(self) for i in values):
            raise IndexError("Subset index out of range.")
        if len(set(values)) != len(values):
            raise ValueError("indices must not contain duplicates.")
        view = type(self)(
            self._dataset, image_columns=list(self.channel_names), mask_columns=list(self.mask_names),
            input_channel_keys=list(self.input_channel_keys), target_channel_keys=list(self.target_channel_keys),
            transforms=list(self.transforms), input_transforms=list(self.input_transforms),
            target_transforms=list(self.target_transforms),
        )
        view._indices = [self._indices[int(i)] for i in values]
        if self._crops is not None:
            view._crops = [self._crops[int(i)] for i in values]
        return view

    def center_crop(self, crop_size: int) -> "HuggingFaceImageDataset":
        """Return one centered square crop per current sample, before transforms.

        Source storage and transform objects are shared; sample state is independent.
        Creation decodes active image planes to determine dimensions, without using
        metadata or retaining pixels. Masks use the same crop when requested.
        """
        return self._crop_view(crop_size, tiled=False)

    def tile(self, crop_size: int) -> "HuggingFaceImageDataset":
        """Return centered, non-overlapping square tiles in sample/y/x order.

        Only full tiles are retained; edge remainders are split around the grid.
        Like center_crop(), crops precede transforms and creation decodes active
        image planes. Metadata repeats the source row for each tile. Subsetting
        and further cropping operate on current-view positions.
        """
        return self._crop_view(crop_size, tiled=True)

    def _crop_view(self, crop_size: int, *, tiled: bool) -> "HuggingFaceImageDataset":
        if (isinstance(crop_size, (bool, np.bool_))
                or not isinstance(crop_size, Integral) or crop_size <= 0):
            raise ValueError("crop_size must be a positive integer (not bool).")
        crop_size = int(crop_size)
        keys = list(dict.fromkeys(self.input_channel_keys + self.target_channel_keys))
        if not keys:
            raise ValueError("Set active channel keys before generating crops.")
        view = self.subset(range(len(self)))
        rows, crops = [], []
        for idx in range(len(self)):
            planes = self._read_planes(idx, keys)
            height, width = next(iter(planes.values())).shape
            if tiled:
                specs = _compute_centered_tile_crops(width, height, crop_size)
            else:
                specs = [(_compute_center_crop(width, height, crop_size), crop_size, crop_size)]
            offset_x, offset_y = self._crops[idx][:2] if self._crops is not None else (0, 0)
            for (x, y), w, h in specs:
                rows.append(self._indices[idx])
                crops.append((offset_x + x, offset_y + y, w, h))
        view._indices = rows
        view._crops = crops
        return view

    @property
    def file_index(self):
        raise NotImplementedError("HF images have no file_index; use metadata instead.")

    @property
    def pil_image_mode(self):
        raise NotImplementedError("HF images retain their individual decoded modes.")

    def to_config(self):
        raise NotImplementedError("Reload the HF source split explicitly; source serialization is unsupported.")

    @classmethod
    def from_config(cls, config):
        raise NotImplementedError("Load an HF Dataset split and pass it to the constructor.")
