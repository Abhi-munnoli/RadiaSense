"""Shared X-ray label order, model construction, and preprocessing."""
import numpy as np
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision.models import densenet121


XRAY_LABELS = (
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural Thickening",
    "Hernia",
)
NO_FINDING_LABEL = "No Finding"
IMAGE_SIZE = (224, 224)
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
MAX_IMAGE_PIXELS = 40_000_000


def build_densenet121() -> nn.Module:
    model = densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, len(XRAY_LABELS))
    return model.to(torch.device("cpu"))


def preprocess_xray_pil(image: Image.Image) -> Tensor:
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image exceeds the {MAX_IMAGE_PIXELS:,}-pixel memory safety limit."
        )
    grayscale = image.convert("L").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixels = np.array(grayscale, dtype=np.float32, copy=True)
    image_tensor = torch.from_numpy(pixels).unsqueeze(0).repeat(3, 1, 1).div_(255.0)
    mean = torch.tensor(IMAGE_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD, dtype=torch.float32).view(3, 1, 1)
    image_tensor.sub_(mean).div_(std)
    return image_tensor


def preprocess_xray_array(image: np.ndarray) -> Tensor:
    image_array = np.asarray(image)
    if image_array.size == 0:
        raise ValueError("X-ray image is empty.")
    if image_array.ndim == 3:
        if image_array.shape[2] == 1:
            image_array = image_array[:, :, 0]
        elif image_array.shape[2] in {3, 4}:
            image_array = image_array[:, :, :3]
        else:
            raise ValueError("X-ray image must have 1, 3, or 4 channels.")
    elif image_array.ndim != 2:
        raise ValueError("X-ray image must be a 2D or 3D image array.")
    if image_array.shape[0] * image_array.shape[1] > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Image exceeds the {MAX_IMAGE_PIXELS:,}-pixel memory safety limit."
        )
    if not np.isfinite(image_array).all():
        raise ValueError("X-ray image contains non-finite pixel values.")

    pixel_values = image_array.astype(np.float32, copy=False)
    if np.issubdtype(image_array.dtype, np.integer) or pixel_values.max() > 1.0:
        pixel_values = pixel_values / 255.0
    pixel_values = np.clip(pixel_values, 0.0, 1.0)
    pixels = np.rint(pixel_values * 255.0).astype(np.uint8)
    return preprocess_xray_pil(Image.fromarray(pixels))
