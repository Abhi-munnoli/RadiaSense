from functools import lru_cache
import hashlib
import json
import math
import pickle
from pathlib import Path
import re
from uuid import uuid4

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from ..core.config import settings
from .xray_model import (
    XRAY_LABELS,
    build_densenet121,
    preprocess_xray_array,
)
from .mri_model import (
    FORMAT_VERSION as MRI_CHECKPOINT_FORMAT_VERSION,
    MRI_LABELS,
    build_mri_model,
    preprocess_mri_array,
)


CHECKPOINT_FORMAT_VERSION = 2


class CheckpointCompatibilityError(ValueError):
    """Raised when an X-ray checkpoint cannot safely serve the 14-label model."""


def _checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _active_xray_checkpoint(directory: Path) -> Path | None:
    manifest_path = directory / "active.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointCompatibilityError(
            "The active X-ray checkpoint manifest could not be read."
        ) from exc
    if not isinstance(manifest, dict):
        raise CheckpointCompatibilityError(
            "The active X-ray checkpoint manifest must be a JSON object."
        )

    filename = manifest.get("checkpoint")
    expected_hash = manifest.get("sha256")
    if (
        not isinstance(filename, str)
        or Path(filename).name != filename
        or Path(filename).suffix.lower() not in {".pth", ".pt"}
        or not isinstance(expected_hash, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash) is None
    ):
        raise CheckpointCompatibilityError(
            "The active X-ray manifest requires a checkpoint filename and SHA-256."
        )

    try:
        checkpoint_path = (directory / filename).resolve(strict=True)
        expected_directory = directory.resolve(strict=True)
    except OSError as exc:
        raise CheckpointCompatibilityError(
            "The active X-ray checkpoint file is unavailable."
        ) from exc
    if checkpoint_path.parent != expected_directory:
        raise CheckpointCompatibilityError(
            "The active X-ray checkpoint must be stored in the X-ray model directory."
        )
    if _checkpoint_sha256(checkpoint_path).lower() != expected_hash.lower():
        raise CheckpointCompatibilityError(
            "The active X-ray checkpoint SHA-256 does not match its manifest."
        )
    return checkpoint_path


def _active_mri_checkpoint(directory: Path) -> Path | None:
    manifest_path = directory / "active.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointCompatibilityError(
            "The active MRI checkpoint manifest could not be read."
        ) from exc
    if not isinstance(manifest, dict):
        raise CheckpointCompatibilityError(
            "The active MRI checkpoint manifest must be a JSON object."
        )
    filename = manifest.get("checkpoint")
    expected_hash = manifest.get("sha256")
    if (
        not isinstance(filename, str)
        or Path(filename).name != filename
        or Path(filename).suffix.lower() not in {".pth", ".pt"}
        or not isinstance(expected_hash, str)
        or re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash) is None
    ):
        raise CheckpointCompatibilityError(
            "The active MRI manifest requires a checkpoint filename and SHA-256."
        )
    try:
        checkpoint_path = (directory / filename).resolve(strict=True)
        expected_directory = directory.resolve(strict=True)
    except OSError as exc:
        raise CheckpointCompatibilityError(
            "The active MRI checkpoint file is unavailable."
        ) from exc
    if checkpoint_path.parent != expected_directory:
        raise CheckpointCompatibilityError(
            "The active MRI checkpoint must be stored in the MRI model directory."
        )
    if _checkpoint_sha256(checkpoint_path).lower() != expected_hash.lower():
        raise CheckpointCompatibilityError(
            "The active MRI checkpoint SHA-256 does not match its manifest."
        )
    return checkpoint_path


def find_checkpoint(modality: str) -> Path | None:
    directory = Path(settings.model_dir) / modality
    if not directory.exists():
        return None
    if modality == "xray":
        return _active_xray_checkpoint(directory)
    if modality == "mri":
        return _active_mri_checkpoint(directory)
    candidates = list(directory.glob("*.pth")) + list(directory.glob("*.pt"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name))


@lru_cache(maxsize=2)
def _load_xray_checkpoint(
    checkpoint_path: str,
    modified_ns: int,
    file_size: int,
) -> tuple[nn.Module, dict[str, float]]:
    del modified_ns, file_size
    path = Path(checkpoint_path)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, EOFError, RuntimeError, pickle.UnpicklingError) as exc:
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {path.name} could not be safely read."
        ) from exc

    if not isinstance(checkpoint, dict):
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {path.name} has no supported metadata."
        )
    if checkpoint.get("model_name") != "DenseNet121" or checkpoint.get("modality") != "xray":
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {path.name} does not identify a DenseNet121 X-ray model."
        )
    checkpoint_labels = checkpoint.get("labels")
    if checkpoint_labels != list(XRAY_LABELS):
        found_count = len(checkpoint_labels) if isinstance(checkpoint_labels, list) else 0
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {path.name} declares {found_count} labels or a different "
            f"label order; this runtime requires exactly {len(XRAY_LABELS)} labels in "
            "the configured order. The checkpoint was not loaded."
        )
    if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {path.name} uses an unsupported format version."
        )
    if checkpoint.get("num_classes") != len(XRAY_LABELS):
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {path.name} does not declare 14 output classes."
        )
    if checkpoint.get("no_finding_is_model_output") is not False:
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {path.name} has invalid No Finding output metadata."
        )

    thresholds = checkpoint.get("thresholds")
    if not isinstance(thresholds, dict) or set(thresholds) != set(XRAY_LABELS):
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {path.name} does not contain thresholds for all 14 labels."
        )
    normalized_thresholds: dict[str, float] = {}
    for label in XRAY_LABELS:
        value = thresholds[label]
        if (
            not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise CheckpointCompatibilityError(
                f"X-ray checkpoint {path.name} has an invalid threshold for {label}."
            )
        normalized_thresholds[label] = float(value)

    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {path.name} has no model state dictionary."
        )
    model = build_densenet121()
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {path.name} is incompatible with the 14-output DenseNet121."
        ) from exc
    model.eval()
    return model, normalized_thresholds


def load_xray_checkpoint(checkpoint_path: Path) -> tuple[nn.Module, dict[str, float]]:
    try:
        resolved_path = checkpoint_path.resolve(strict=True)
        stat = resolved_path.stat()
    except OSError as exc:
        raise CheckpointCompatibilityError(
            f"X-ray checkpoint {checkpoint_path.name} is unavailable."
        ) from exc
    return _load_xray_checkpoint(
        str(resolved_path),
        stat.st_mtime_ns,
        stat.st_size,
    )


@lru_cache(maxsize=2)
def _load_mri_checkpoint(
    checkpoint_path: str,
    modified_ns: int,
    file_size: int,
) -> nn.Module:
    del modified_ns, file_size
    path = Path(checkpoint_path)
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, EOFError, RuntimeError, pickle.UnpicklingError) as exc:
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {path.name} could not be safely read."
        ) from exc
    if not isinstance(checkpoint, dict):
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {path.name} has no supported metadata."
        )
    if (
        checkpoint.get("model_name") != "ResNet18"
        or checkpoint.get("architecture") != "resnet18"
        or checkpoint.get("modality") != "mri"
    ):
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {path.name} does not identify a ResNet18 MRI model."
        )
    if checkpoint.get("format_version") != MRI_CHECKPOINT_FORMAT_VERSION:
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {path.name} uses an unsupported format version."
        )
    if checkpoint.get("labels") != list(MRI_LABELS):
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {path.name} has invalid or differently ordered MRI labels."
        )
    if checkpoint.get("num_classes") != len(MRI_LABELS):
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {path.name} must declare exactly 4 output classes."
        )
    preprocessing = checkpoint.get("preprocessing")
    if not isinstance(preprocessing, dict):
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {path.name} has no preprocessing metadata."
        )
    if (
        preprocessing.get("image_size") != [224, 224]
        or preprocessing.get("mean") != [0.485, 0.456, 0.406]
        or preprocessing.get("std") != [0.229, 0.224, 0.225]
        or preprocessing.get("color_mode") != "RGB"
    ):
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {path.name} has incompatible preprocessing metadata."
        )
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {path.name} has no model state dictionary."
        )
    model = build_mri_model(pretrained=False)
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {path.name} is incompatible with the 4-output ResNet18."
        ) from exc
    model.eval()
    return model


def load_mri_checkpoint(checkpoint_path: Path) -> nn.Module:
    try:
        resolved_path = checkpoint_path.resolve(strict=True)
        stat = resolved_path.stat()
    except OSError as exc:
        raise CheckpointCompatibilityError(
            f"MRI checkpoint {checkpoint_path.name} is unavailable."
        ) from exc
    return _load_mri_checkpoint(
        str(resolved_path),
        stat.st_mtime_ns,
        stat.st_size,
    )


def _demo_result(labels: tuple[str, ...] | list[str], detail: str) -> dict:
    return {
        "status": "Demo",
        "detail": detail,
        "predictions": [
            {"label": label, "probability": None, "threshold": None, "positive": False}
            for label in labels
        ],
        "demo_mode": True,
        "model_name": "No trained model loaded",
        "model_version": "demo",
    }


def classify(image: np.ndarray, modality: str) -> dict:
    checkpoint = find_checkpoint(modality)
    if modality == "xray" and checkpoint is not None:
        model, thresholds = load_xray_checkpoint(checkpoint)
        image_tensor = preprocess_xray_array(image).unsqueeze(0).to("cpu")
        with torch.inference_mode():
            logits = model(image_tensor)
            if logits.shape != (1, len(XRAY_LABELS)):
                raise CheckpointCompatibilityError(
                    "The loaded X-ray model did not return 14 class logits."
                )
            probabilities_tensor = torch.sigmoid(logits)
            if (
                not torch.isfinite(logits).all()
                or not torch.isfinite(probabilities_tensor).all()
                or torch.any(probabilities_tensor < 0)
                or torch.any(probabilities_tensor > 1)
            ):
                raise CheckpointCompatibilityError(
                    "The X-ray model produced non-finite or out-of-range probabilities."
                )
            probabilities = probabilities_tensor[0].tolist()
        predictions = [
            {
                "label": label,
                "probability": float(probability),
                "threshold": thresholds[label],
                "positive": probability >= thresholds[label],
            }
            for label, probability in zip(XRAY_LABELS, probabilities, strict=True)
        ]
        return {
            "status": "Complete",
            "detail": "Research inference only; not validated for clinical use.",
            "predictions": predictions,
            "demo_mode": False,
            "model_name": "DenseNet121",
            "model_version": checkpoint.stem,
        }

    if modality == "mri" and checkpoint is not None:
        model = load_mri_checkpoint(checkpoint)
        image_tensor = preprocess_mri_array(image).unsqueeze(0).to("cpu")
        with torch.inference_mode():
            logits = model(image_tensor)
            if logits.shape != (1, len(MRI_LABELS)):
                raise CheckpointCompatibilityError(
                    "The loaded MRI model did not return 4 class logits."
                )
            probabilities_tensor = torch.softmax(logits, dim=1)
            if (
                not torch.isfinite(logits).all()
                or not torch.isfinite(probabilities_tensor).all()
                or torch.any(probabilities_tensor < 0)
                or torch.any(probabilities_tensor > 1)
            ):
                raise CheckpointCompatibilityError(
                    "The MRI model produced non-finite or out-of-range probabilities."
                )
            probabilities = probabilities_tensor[0].tolist()
        predicted_index = int(max(range(len(MRI_LABELS)), key=lambda index: probabilities[index]))
        predictions = [
            {
                "label": label,
                "probability": float(probability),
                "threshold": 0.5,
                "positive": index == predicted_index,
            }
            for index, (label, probability) in enumerate(zip(MRI_LABELS, probabilities, strict=True))
        ]
        return {
            "status": "Complete",
            "detail": "Research inference only; not validated for clinical use.",
            "predictions": predictions,
            "demo_mode": False,
            "model_name": "ResNet18",
            "model_version": checkpoint.stem,
            "predicted_class": MRI_LABELS[predicted_index],
            "confidence": float(probabilities[predicted_index]),
        }

    if checkpoint is not None:
        return {
            "status": "NotImplemented",
            "detail": "A checkpoint was found, but no compatible inference adapter has been registered.",
            "predictions": [],
            "demo_mode": False,
            "model_name": "Registered checkpoint",
            "model_version": checkpoint.stem,
        }

    labels = XRAY_LABELS if modality == "xray" else MRI_LABELS
    return _demo_result(
        labels,
        "Demo mode: no trained checkpoint is loaded. This output is not a medical prediction.",
    )


def make_xray_gradcam(
    image: np.ndarray,
    scan_id: str,
    target_label: str | None = None,
) -> tuple[str, str, str]:
    checkpoint_path = find_checkpoint("xray")
    if checkpoint_path is None:
        raise FileNotFoundError("No compatible X-ray checkpoint is available for Grad-CAM.")
    model, _ = load_xray_checkpoint(checkpoint_path)
    image_tensor = preprocess_xray_array(image).unsqueeze(0).to("cpu")
    heatmap, selected_label = compute_xray_gradcam(
        model, image_tensor, target_label=target_label
    )

    source = np.asarray(image, dtype=np.float32)
    if source.ndim == 2:
        source = np.repeat(source[:, :, None], 3, axis=2)
    elif source.ndim == 3 and source.shape[2] == 1:
        source = np.repeat(source, 3, axis=2)
    elif source.ndim == 3 and source.shape[2] >= 3:
        source = source[:, :, :3]
    else:
        raise ValueError("X-ray image must have 1, 3, or 4 channels.")
    if np.issubdtype(np.asarray(image).dtype, np.integer) or source.max() > 1:
        source = source / 255.0
    base = np.rint(np.clip(source, 0.0, 1.0) * 255).astype(np.uint8)
    heatmap_pixels = np.rint(heatmap * 255).astype(np.uint8)
    heatmap_pixels = cv2.resize(
        heatmap_pixels,
        (base.shape[1], base.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    color_map = cv2.applyColorMap(heatmap_pixels, cv2.COLORMAP_JET)
    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(base, 0.65, color_map, 0.35, 0)

    output_dir = Path(settings.upload_dir) / "derived"
    output_dir.mkdir(parents=True, exist_ok=True)
    target_index = XRAY_LABELS.index(selected_label)
    artifact_id = uuid4().hex[:8]
    heatmap_path = output_dir / f"{scan_id}_gradcam_{target_index}_{artifact_id}.png"
    overlay_path = output_dir / f"{scan_id}_overlay_{target_index}_{artifact_id}.png"
    Image.fromarray(color_map).save(heatmap_path)
    Image.fromarray(overlay).save(overlay_path)
    return str(heatmap_path), str(overlay_path), selected_label


def compute_xray_gradcam(
    model: nn.Module,
    image_tensor: Tensor,
    target_label: str | None = None,
) -> tuple[np.ndarray, str]:
    if image_tensor.shape != (1, 3, 224, 224):
        raise ValueError("Grad-CAM expects one preprocessed 224x224 X-ray image.")
    model.eval()
    with torch.enable_grad():
        feature_maps = model.features(image_tensor)
        activations = F.relu(feature_maps, inplace=False)
        pooled = F.adaptive_avg_pool2d(activations, (1, 1)).flatten(1)
        logits = model.classifier(pooled)
        if target_label is None:
            target_index = int(logits[0].argmax().item())
        else:
            try:
                target_index = XRAY_LABELS.index(target_label)
            except ValueError as exc:
                raise ValueError(f"Unsupported X-ray Grad-CAM label: {target_label}") from exc
        gradients = torch.autograd.grad(logits[0, target_index], activations)[0]
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        activation_map = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        activation_map = F.interpolate(
            activation_map,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )[0, 0]

    maximum = float(activation_map.max().item())
    if maximum > 0:
        activation_map = activation_map / maximum
    return activation_map.detach().cpu().numpy(), XRAY_LABELS[target_index]


def compute_mri_gradcam(
    model: nn.Module,
    image_tensor: Tensor,
    target_label: str | None = None,
) -> tuple[np.ndarray, str]:
    if image_tensor.shape != (1, 3, 224, 224):
        raise ValueError("MRI Grad-CAM expects one preprocessed 224x224 image.")
    model.eval()
    activations: list[Tensor] = []
    gradients: list[Tensor] = []

    def forward_hook(_module, _inputs, output):
        activations.append(output)

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0])

    handle_forward = model.layer4.register_forward_hook(forward_hook)
    handle_backward = model.layer4.register_full_backward_hook(backward_hook)
    try:
        with torch.enable_grad():
            logits = model(image_tensor)
            if target_label is None:
                target_index = int(logits[0].argmax().item())
            else:
                try:
                    target_index = MRI_LABELS.index(target_label)
                except ValueError as exc:
                    raise ValueError(f"Unsupported MRI Grad-CAM label: {target_label}") from exc
            torch.autograd.grad(logits[0, target_index], activations[0])[0]
            weights = gradients[0].mean(dim=(2, 3), keepdim=True)
            activation_map = torch.relu((weights * activations[0]).sum(dim=1, keepdim=True))
            activation_map = F.interpolate(
                activation_map, size=(224, 224), mode="bilinear", align_corners=False
            )[0, 0]
    finally:
        handle_forward.remove()
        handle_backward.remove()
    maximum = float(activation_map.max().item())
    if maximum > 0:
        activation_map = activation_map / maximum
    return activation_map.detach().cpu().numpy(), MRI_LABELS[target_index]


def make_mri_gradcam(
    image: np.ndarray,
    scan_id: str,
    target_label: str | None = None,
) -> tuple[str, str, str]:
    checkpoint_path = find_checkpoint("mri")
    if checkpoint_path is None:
        raise FileNotFoundError("No compatible MRI checkpoint is available for Grad-CAM.")
    model = load_mri_checkpoint(checkpoint_path)
    image_tensor = preprocess_mri_array(image).unsqueeze(0).to("cpu")
    heatmap, selected_label = compute_mri_gradcam(model, image_tensor, target_label)

    source = np.asarray(image, dtype=np.float32)
    if source.ndim == 2:
        source = np.repeat(source[:, :, None], 3, axis=2)
    elif source.ndim == 3 and source.shape[2] == 1:
        source = np.repeat(source, 3, axis=2)
    elif source.ndim == 3 and source.shape[2] >= 3:
        source = source[:, :, :3]
    else:
        raise ValueError("MRI image must have 1, 3, or 4 channels.")
    if np.issubdtype(np.asarray(image).dtype, np.integer) or source.max() > 1:
        source = source / 255.0
    base = np.rint(np.clip(source, 0.0, 1.0) * 255).astype(np.uint8)
    heatmap_pixels = np.rint(heatmap * 255).astype(np.uint8)
    heatmap_pixels = cv2.resize(
        heatmap_pixels, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_LINEAR
    )
    color_map = cv2.applyColorMap(heatmap_pixels, cv2.COLORMAP_JET)
    color_map = cv2.cvtColor(color_map, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(base, 0.65, color_map, 0.35, 0)

    output_dir = Path(settings.upload_dir) / "derived"
    output_dir.mkdir(parents=True, exist_ok=True)
    target_index = MRI_LABELS.index(selected_label)
    artifact_id = uuid4().hex[:8]
    heatmap_path = output_dir / f"{scan_id}_mri_gradcam_{target_index}_{artifact_id}.png"
    overlay_path = output_dir / f"{scan_id}_mri_overlay_{target_index}_{artifact_id}.png"
    Image.fromarray(color_map).save(heatmap_path)
    Image.fromarray(overlay).save(overlay_path)
    return str(heatmap_path), str(overlay_path), selected_label


def make_demo_heatmap(image: np.ndarray, scan_id: str) -> tuple[str, str]:
    directory = Path(settings.upload_dir) / "derived"
    directory.mkdir(parents=True, exist_ok=True)
    heatmap_path = directory / f"{scan_id}_heatmap.png"
    overlay_path = directory / f"{scan_id}_overlay.png"
    base = np.clip(image * 255, 0, 255).astype(np.uint8)
    heatmap = np.zeros_like(base)
    heatmap[..., 1] = 20
    heatmap[..., 2] = 40
    cv2.putText(heatmap, "Demo - no model attention", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)
    overlay = cv2.addWeighted(base, 0.92, heatmap, 0.08, 0)
    Image.fromarray(heatmap).save(heatmap_path)
    Image.fromarray(overlay).save(overlay_path)
    return str(heatmap_path), str(overlay_path)
