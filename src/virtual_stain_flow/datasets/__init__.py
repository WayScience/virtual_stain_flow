"""Dataset adapters for virtual staining workflows."""

from .hf_dataset import HuggingFaceImageDataset
from .base_dataset import BaseImageDataset
from .crop_dataset import CropImageDataset
from .monai_aug_adapter_dataset import MonaiAdapter

__all__ = ["HuggingFaceImageDataset", "BaseImageDataset", "CropImageDataset", "MonaiAdapter"]
