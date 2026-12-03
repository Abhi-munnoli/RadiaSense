"""MRI-specific label order, preprocessing, and ResNet18 construction."""
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision.models import resnet18


MRI_LABELS = ("Glioma", "Meningioma", "Pituitary tumor", "No tumor")
IMAGE_SIZE = (224, 224)
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
FORMAT_VERSION = 2
MAX_IMAGE_PIXELS = 40_000_000


def build_mri_model(pretrained: bool = False) -> nn.Module:
    model = resnet18(weights="DEFAULT" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, len(MRI_LABELS))
    return model.to(torch.device("cpu"))


def preprocess_mri_pil(image: Image.Image) -> Tensor:
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ValueError(f"MRI image exceeds the {MAX_IMAGE_PIXELS:,}-pixel limit.")
    rgb = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixels = np.asarray(rgb, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(pixels).permute(2, 0, 1)
    mean = torch.tensor(IMAGE_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD).view(3, 1, 1)
    return tensor.sub(mean).div(std)


def preprocess_mri_array(image: np.ndarray) -> Tensor:
    array = np.asarray(image)
    if array.size == 0:
        raise ValueError("MRI image is empty.")
    if array.ndim == 3:
        if array.shape[2] == 1:
            array = np.repeat(array, 3, axis=2)
        elif array.shape[2] in {3, 4}:
            array = array[:, :, :3]
        else:
            raise ValueError("MRI image must have 1, 3, or 4 channels.")
    elif array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    else:
        raise ValueError("MRI image must be 2D or 3D.")
    if array.shape[0] * array.shape[1] > MAX_IMAGE_PIXELS:
        raise ValueError(f"MRI image exceeds the {MAX_IMAGE_PIXELS:,}-pixel limit.")
    if not np.isfinite(array).all():
        raise ValueError("MRI image contains non-finite pixel values.")
    values = array.astype(np.float32, copy=False)
    if np.issubdtype(array.dtype, np.integer) or values.max() > 1.0:
        values = values / 255.0
    pixels = np.rint(np.clip(values, 0.0, 1.0) * 255.0).astype(np.uint8)
    return preprocess_mri_pil(Image.fromarray(pixels))


def validate_mri_labels(labels: Iterable[str]) -> bool:
    return tuple(labels) == MRI_LABELS
