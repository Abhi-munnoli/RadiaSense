"""CPU training entry point for locally prepared multi-label chest X-rays."""
import argparse
import copy
import csv
import hashlib
import json
import logging
import os
import pickle
import random
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from ..core.config import settings
from .xray_model import (
    NO_FINDING_LABEL,
    IMAGE_SIZE,
    XRAY_LABELS,
    build_densenet121,
    preprocess_xray_pil,
)
logger = logging.getLogger("radiasense.training")
POSITIVE_WEIGHT_MAX = 10.0
IMAGENET_DENSENET121_SHA256_PREFIX = "a639ec97"
THRESHOLD_SELECTION_METHOD = (
    "Per-label validation F1 maximization over observed probabilities and 0.5; "
    "ties prefer the threshold closest to 0.5, then the higher threshold."
)


class TrainingError(Exception):
    """Raised when dataset preparation or model training cannot continue."""


@dataclass(frozen=True)
class ImageRecord:
    image_path: Path
    patient_id: str
    split: str
    labels: tuple[float, ...]


def build_model(pretrained_weights_path: Path | None = None) -> nn.Module:
    """Create a CPU DenseNet121, optionally loading verified local ImageNet features."""
    model = build_densenet121()
    if pretrained_weights_path is None:
        return model

    weights_path = Path(pretrained_weights_path).expanduser().resolve()
    if not weights_path.is_file():
        raise TrainingError(f"ImageNet weights file does not exist: {weights_path}")
    digest = _sha256_file(weights_path)
    if not digest.startswith(IMAGENET_DENSENET121_SHA256_PREFIX):
        raise TrainingError(
            "ImageNet weights do not match the official DenseNet121 IMAGENET1K_V1 "
            "SHA-256 prefix; weights were not loaded."
        )
    try:
        state_dict = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True,
        )
    except (OSError, EOFError, RuntimeError, pickle.UnpicklingError) as exc:
        raise TrainingError("ImageNet weights could not be safely read.") from exc
    if not isinstance(state_dict, dict):
        raise TrainingError("ImageNet weights are not a supported state dictionary.")
    feature_state = {
        key.removeprefix("features."): value
        for key, value in state_dict.items()
        if isinstance(key, str) and key.startswith("features.")
    }
    if not feature_state or not all(
        isinstance(value, Tensor) for value in feature_state.values()
    ):
        raise TrainingError("ImageNet weights do not contain DenseNet121 features.")
    try:
        model.features.load_state_dict(feature_state, strict=True)
    except RuntimeError as exc:
        raise TrainingError(
            "ImageNet feature weights are incompatible with DenseNet121."
        ) from exc
    return model


def load_manifest(
    dataset_dir: Path,
    splits_to_load: set[str] | None = None,
) -> dict[str, list[ImageRecord]]:
    manifest_path = dataset_dir / "labels.csv"
    if not manifest_path.is_file():
        raise TrainingError(
            f"Missing {manifest_path}. Add a local labels.csv; datasets are never downloaded."
        )

    required_columns = {
        "image_path",
        "patient_id",
        "split",
        *XRAY_LABELS,
        NO_FINDING_LABEL,
    }
    if splits_to_load is None:
        selected_splits = {"train", "val", "test"}
        records: dict[str, list[ImageRecord]] = {"train": [], "val": []}
    else:
        selected_splits = {
            "val" if split == "validation" else split for split in splits_to_load
        }
        if not selected_splits or not selected_splits.issubset(
            {"train", "val", "test"}
        ):
            raise TrainingError("Requested manifest splits must be train, val, or test.")
        records = {split: [] for split in selected_splits}
    patient_splits: dict[str, str] = {}
    seen_images: set[Path] = set()

    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as manifest:
            reader = csv.DictReader(manifest)
            if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise TrainingError("labels.csv must have one unique header row.")
            missing = required_columns.difference(reader.fieldnames)
            if missing:
                raise TrainingError(
                    "labels.csv is missing required columns: " + ", ".join(sorted(missing))
                )

            for row_number, row in enumerate(reader, start=2):
                split = (row.get("split") or "").strip().lower()
                if split not in {"train", "val", "validation", "test"}:
                    raise TrainingError(
                        f"Unsupported split {split!r} on labels.csv row {row_number}; "
                        "use train, val, validation, or test."
                    )
                split = "val" if split == "validation" else split
                if split not in selected_splits:
                    continue
                if None in row:
                    raise TrainingError(
                        f"Too many CSV fields on labels.csv row {row_number}."
                    )
                image_value = (row.get("image_path") or "").strip()
                patient_id = (row.get("patient_id") or "").strip()
                if not image_value or not patient_id:
                    raise TrainingError(
                        f"labels.csv row {row_number} needs image_path and patient_id."
                    )

                relative_image = Path(image_value)
                if relative_image.is_absolute():
                    raise TrainingError(
                        f"Image paths must be relative to the dataset directory "
                        f"(row {row_number})."
                    )
                image_path = (dataset_dir / relative_image).resolve()
                try:
                    image_path.relative_to(dataset_dir.resolve())
                except ValueError as exc:
                    raise TrainingError(
                        f"Image path escapes the dataset directory on row {row_number}."
                    ) from exc
                if not image_path.is_file():
                    raise TrainingError(
                        f"Image file does not exist on labels.csv row {row_number}: "
                        f"{relative_image}"
                    )
                if image_path in seen_images:
                    raise TrainingError(
                        f"Image is listed more than once in labels.csv: {relative_image}"
                    )
                seen_images.add(image_path)

                previous_split = patient_splits.setdefault(patient_id, split)
                if previous_split != split:
                    raise TrainingError(
                        f"Patient {patient_id!r} appears in multiple data splits."
                    )

                values: list[float] = []
                for label in XRAY_LABELS:
                    value = (row.get(label) or "").strip()
                    if value not in {"0", "1"}:
                        raise TrainingError(
                            f"Expected binary 0/1 for {label!r} on labels.csv row {row_number}."
                        )
                    values.append(float(value))

                no_finding = (row.get(NO_FINDING_LABEL) or "").strip()
                if no_finding not in {"0", "1"}:
                    raise TrainingError(
                        f"Expected binary 0/1 for {NO_FINDING_LABEL!r} "
                        f"on labels.csv row {row_number}."
                    )
                if no_finding == "1" and any(values):
                    raise TrainingError(
                        f"{NO_FINDING_LABEL} cannot be positive with a disease label "
                        f"on labels.csv row {row_number}."
                    )

                if split in records:
                    records[split].append(
                        ImageRecord(image_path, patient_id, split, tuple(values))
                    )
    except (OSError, csv.Error) as exc:
        raise TrainingError(f"Could not read dataset manifest {manifest_path}: {exc}") from exc

    for split in records:
        if records[split]:
            continue
        split_name = "validation (val)" if split == "val" else split
        raise TrainingError(f"labels.csv must contain at least one {split_name} image.")
    return records


class XRayDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, records: list[ImageRecord]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        record = self.records[index]
        try:
            with Image.open(record.image_path) as image:
                image_tensor = preprocess_xray_pil(image)
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
            raise TrainingError(f"Could not decode image {record.image_path}: {exc}") from exc

        label_tensor = torch.tensor(record.labels, dtype=torch.float32)
        return image_tensor, label_tensor


def _compute_positive_weights(records: list[ImageRecord]) -> Tensor:
    if not records:
        raise TrainingError("Cannot calculate class weights from an empty training split.")
    targets = np.asarray([record.labels for record in records], dtype=np.float64)
    positive_counts = targets.sum(axis=0)
    negative_counts = len(records) - positive_counts
    weights = np.ones(len(XRAY_LABELS), dtype=np.float32)
    observed_positives = positive_counts > 0
    weights[observed_positives] = np.clip(
        negative_counts[observed_positives] / positive_counts[observed_positives],
        1.0,
        POSITIVE_WEIGHT_MAX,
    )
    return torch.from_numpy(weights)


def _atomic_json_save(data: dict[str, Any], destination: Path) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(data, temporary_file, indent=2)
            temporary_file.write("\n")
        os.replace(temporary_path, destination)
    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise TrainingError(f"Could not save metrics file {destination}: {exc}") from exc


def _atomic_csv_save(
    destination: Path,
    fieldnames: list[str],
    rows: list[dict[str, Any]],
) -> None:
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            writer = csv.DictWriter(temporary_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, destination)
    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise TrainingError(f"Could not save CSV report {destination}: {exc}") from exc


def _save_threshold_reports(
    threshold_analysis: dict[str, Any],
    output_dir: Path,
    timestamp: str,
) -> tuple[Path, Path]:
    json_path = output_dir / "xray" / f"thresholds_{timestamp}.json"
    csv_path = output_dir / "xray" / f"thresholds_{timestamp}.csv"
    if json_path.exists() or csv_path.exists():
        raise TrainingError("Refusing to overwrite an existing threshold report.")
    _atomic_json_save(threshold_analysis, json_path)

    temporary_path: Path | None = None
    metric_names = (
        "threshold",
        "tp",
        "fp",
        "tn",
        "fn",
        "precision",
        "recall",
        "f1",
        "specificity",
        "accuracy",
        "roc_auc",
        "average_precision",
    )
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=csv_path.parent,
            prefix=f".{csv_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            fieldnames = [
                "label",
                "positive_validation_cases",
                "validation_sample_count",
                "threshold_selection_method",
                "selection_status",
                *[f"default_{name}" for name in metric_names],
                *[f"selected_{name}" for name in metric_names],
            ]
            writer = csv.DictWriter(temporary_file, fieldnames=fieldnames)
            writer.writeheader()
            for label, label_metrics in threshold_analysis["per_class"].items():
                default_metrics = label_metrics["default_0_5"]
                selected_metrics = label_metrics["selected"]
                row: dict[str, Any] = {
                    "label": label,
                    "positive_validation_cases": label_metrics[
                        "positive_validation_cases"
                    ],
                    "validation_sample_count": threshold_analysis[
                        "validation_sample_count"
                    ],
                    "threshold_selection_method": threshold_analysis["method"],
                    "selection_status": selected_metrics["selection_status"],
                }
                row.update(
                    {
                        f"default_{name}": default_metrics.get(name)
                        for name in metric_names
                    }
                )
                row.update(
                    {
                        f"selected_{name}": selected_metrics.get(name)
                        for name in metric_names
                    }
                )
                writer.writerow(row)
        os.replace(temporary_path, csv_path)
    except OSError as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise TrainingError(f"Could not save threshold CSV {csv_path}: {exc}") from exc
    return json_path, csv_path


def _save_calibration_reports(
    analysis: dict[str, Any],
    output_dir: Path,
    timestamp: str,
) -> tuple[Path, Path]:
    json_path = output_dir / "xray" / f"calibration_{timestamp}.json"
    csv_path = output_dir / "xray" / f"calibration_{timestamp}.csv"
    if json_path.exists() or csv_path.exists():
        raise TrainingError("Refusing to overwrite an existing calibration report.")
    _atomic_json_save(analysis, json_path)

    metric_names = (
        "threshold",
        "tp",
        "fp",
        "tn",
        "fn",
        "precision",
        "recall",
        "f1",
        "specificity",
        "accuracy",
        "roc_auc",
        "average_precision",
    )
    rows: list[dict[str, Any]] = []
    for label, per_class in analysis["per_class"].items():
        row: dict[str, Any] = {
            "label": label,
            "positive_cases": per_class["positive_cases"],
            "negative_cases": per_class["negative_cases"],
            "calibration_sample_count": analysis["sample_count"],
            "threshold_selection_method": analysis["method"],
            "selection_status": per_class["selected"]["selection_status"],
        }
        for kind in ("default_0_5", "selected"):
            for name in metric_names:
                row[f"{kind}_{name}"] = per_class[kind].get(name)
        rows.append(row)
    _atomic_csv_save(
        csv_path,
        [
            "label",
            "positive_cases",
            "negative_cases",
            "calibration_sample_count",
            "threshold_selection_method",
            "selection_status",
            *[
                f"{kind}_{name}"
                for kind in ("default_0_5", "selected")
                for name in metric_names
            ],
        ],
        rows,
    )
    return json_path, csv_path


def _save_test_reports(
    report: dict[str, Any],
    output_dir: Path,
    timestamp: str,
) -> tuple[Path, Path]:
    json_path = output_dir / "xray" / f"test_metrics_{timestamp}.json"
    csv_path = output_dir / "xray" / f"test_metrics_{timestamp}.csv"
    if json_path.exists() or csv_path.exists():
        raise TrainingError("Refusing to overwrite an existing official test report.")
    _atomic_json_save(report, json_path)

    metric_names = (
        "threshold",
        "positive_cases",
        "negative_cases",
        "tp",
        "fp",
        "tn",
        "fn",
        "precision",
        "recall",
        "f1",
        "specificity",
        "accuracy",
        "roc_auc",
        "average_precision",
    )
    rows = [
        {"label": label, **metrics}
        for label, metrics in report["evaluation"]["per_class"].items()
    ]
    _atomic_csv_save(csv_path, ["label", *metric_names], rows)
    return json_path, csv_path


def _save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    destination: Path,
    epoch: int,
    epochs: int,
    batch_size: int,
    learning_rate: float = 1e-4,
    seed: int = 42,
    train_samples: int | None = None,
    validation_samples: int | None = None,
    thresholds: dict[str, float] | None = None,
    positive_weights: list[float] | None = None,
    model_state_dict: dict[str, Tensor] | None = None,
    optimizer_state_dict: dict[str, Any] | None = None,
    training_config_extra: dict[str, Any] | None = None,
    status: str = "epoch_complete",
    pretrained_weights_path: Path | None = None,
) -> None:
    if destination.exists():
        raise TrainingError(f"Refusing to overwrite existing checkpoint {destination}.")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        training_config = {
            "device": "cpu",
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "seed": seed,
            "num_workers": 0,
            "train_samples": train_samples,
            "validation_samples": validation_samples,
            "imbalance_strategy": (
                "BCEWithLogitsLoss pos_weight = clip(negative/positive, 1, 10); "
                "zero-positive labels use 1"
            ),
            "positive_weights": positive_weights,
            **(training_config_extra or {}),
        }
        torch.save(
            {
                "model_name": "DenseNet121",
                "modality": "xray",
                "format_version": 2,
                "labels": list(XRAY_LABELS),
                "num_classes": len(XRAY_LABELS),
                "model_config": {
                    "architecture": "DenseNet121",
                    "pretrained": pretrained_weights_path is not None,
                    "pretrained_weights_sha256": (
                        _sha256_file(pretrained_weights_path)
                        if pretrained_weights_path is not None
                        else None
                    ),
                    "input_channels": 3,
                    "image_size": list(IMAGE_SIZE),
                    "output_count": len(XRAY_LABELS),
                    "output_labels": list(XRAY_LABELS),
                    "loss": "BCEWithLogitsLoss(pos_weight)",
                },
                "training_config": training_config,
                "no_finding_is_model_output": False,
                "thresholds": thresholds or {label: 0.5 for label in XRAY_LABELS},
                "epoch": epoch,
                "epochs": epochs,
                "batch_size": batch_size,
                "device": "cpu",
                "status": status,
                "model_state_dict": model_state_dict or model.state_dict(),
                "optimizer_state_dict": optimizer_state_dict or optimizer.state_dict(),
            },
            temporary_path,
        )
        os.replace(temporary_path, destination)
    except (OSError, RuntimeError) as exc:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise TrainingError(f"Could not save checkpoint {destination}: {exc}") from exc


def _evaluate(
    model: nn.Module,
    data_loader: DataLoader[tuple[Tensor, Tensor]],
    positive_weights: Tensor | None = None,
) -> dict[str, Any]:
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weights)
    true_positive = torch.zeros(len(XRAY_LABELS), dtype=torch.int64)
    false_positive = torch.zeros(len(XRAY_LABELS), dtype=torch.int64)
    false_negative = torch.zeros(len(XRAY_LABELS), dtype=torch.int64)
    true_negative = torch.zeros(len(XRAY_LABELS), dtype=torch.int64)
    loss_total = 0.0
    sample_count = 0
    all_targets: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []

    model.eval()
    with torch.inference_mode():
        for images, labels in data_loader:
            logits = model(images.to("cpu"))
            if logits.shape != labels.shape or logits.shape[1] != len(XRAY_LABELS):
                raise TrainingError(
                    "DenseNet121 logits and targets must have the same 14-label shape."
                )
            if not torch.isfinite(logits).all():
                raise TrainingError("Model produced non-finite validation logits.")
            loss = criterion(logits, labels)
            probabilities = torch.sigmoid(logits)
            predictions = probabilities >= 0.5
            actual = labels >= 0.5
            true_positive += (predictions & actual).sum(dim=0)
            false_positive += (predictions & ~actual).sum(dim=0)
            false_negative += (~predictions & actual).sum(dim=0)
            true_negative += (~predictions & ~actual).sum(dim=0)
            batch_count = labels.size(0)
            loss_total += loss.item() * batch_count
            sample_count += batch_count
            all_targets.append(labels.numpy())
            all_probabilities.append(probabilities.numpy())

    target_values = np.concatenate(all_targets, axis=0)
    probability_values = np.concatenate(all_probabilities, axis=0)

    per_class: dict[str, dict[str, int | float | None]] = {}
    precisions: list[float | None] = []
    recalls: list[float | None] = []
    f1_scores: list[float | None] = []
    aucs: list[float | None] = []
    accuracies: list[float] = []
    for index, label in enumerate(XRAY_LABELS):
        tp = int(true_positive[index].item())
        fp = int(false_positive[index].item())
        fn = int(false_negative[index].item())
        tn = int(true_negative[index].item())
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1_denominator = 2 * tp + fp + fn
        f1 = 2 * tp / f1_denominator if f1_denominator else None
        accuracy = (tp + tn) / sample_count
        auc = _binary_auc(target_values[:, index], probability_values[:, index])
        average_precision = _average_precision(
            target_values[:, index], probability_values[:, index]
        )
        specificity = tn / (tn + fp) if tn + fp else None
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc": auc,
            "roc_auc": auc,
            "average_precision": average_precision,
            "accuracy": accuracy,
            "specificity": specificity,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "positive_support": tp + fn,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        aucs.append(auc)
        accuracies.append(accuracy)

    def defined_mean(values: list[float | None]) -> float | None:
        defined = [value for value in values if value is not None]
        return sum(defined) / len(defined) if defined else None

    return {
        "sample_count": sample_count,
        "loss": loss_total / sample_count,
        "threshold": 0.5,
        "per_class": per_class,
        "threshold_analysis": _analyze_thresholds(
            target_values, probability_values
        ),
        "macro_average": {
            "precision": defined_mean(precisions),
            "recall": defined_mean(recalls),
            "f1": defined_mean(f1_scores),
            "auc": defined_mean(aucs),
            "average_precision": defined_mean(
                [metrics["average_precision"] for metrics in per_class.values()]
            ),
            "specificity": defined_mean(
                [metrics["specificity"] for metrics in per_class.values()]
            ),
            "accuracy": sum(accuracies) / len(accuracies),
        },
    }


def _classification_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, int | float | None]:
    actual = np.asarray(targets, dtype=bool)
    predicted = np.asarray(probabilities, dtype=np.float64) >= threshold
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted & ~actual))
    tn = int(np.count_nonzero(~predicted & ~actual))
    fn = int(np.count_nonzero(~predicted & actual))
    metrics = _metrics_from_confusion(tp, fp, tn, fn)
    return {
        "threshold": float(threshold),
        **metrics,
        "roc_auc": _binary_auc(actual, probabilities),
        "average_precision": _average_precision(actual, probabilities),
    }


def _metrics_from_confusion(
    tp: int,
    fp: int,
    tn: int,
    fn: int,
) -> dict[str, int | float | None]:
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1_denominator = 2 * tp + fp + fn
    f1 = 2 * tp / f1_denominator if f1_denominator else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "positive_cases": tp + fn,
        "negative_cases": tn + fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "accuracy": (
            (tp + tn) / (tp + fp + tn + fn)
            if tp + fp + tn + fn
            else None
        ),
    }


def _select_f1_threshold(targets: np.ndarray, probabilities: np.ndarray) -> tuple[float, str]:
    actual = np.asarray(targets, dtype=bool)
    if not np.any(actual):
        return 0.5, "not_selected_no_positive_validation_cases"

    candidates = np.unique(
        np.concatenate((np.asarray([0.5]), np.asarray(probabilities, dtype=np.float64)))
    )
    order = np.argsort(-probabilities, kind="mergesort")
    sorted_scores = probabilities[order]
    cumulative_true_positives = np.cumsum(actual[order], dtype=np.int64)
    positive_count = int(np.count_nonzero(actual))
    scored: list[tuple[float, float]] = []
    for candidate in candidates:
        predicted_count = int(
            np.searchsorted(-sorted_scores, -candidate, side="right")
        )
        true_positives = (
            int(cumulative_true_positives[predicted_count - 1])
            if predicted_count
            else 0
        )
        denominator = predicted_count + positive_count
        f1 = 2 * true_positives / denominator if denominator else None
        if f1 is not None:
            scored.append((f1, float(candidate)))
    best_f1 = max(score for score, _ in scored)
    tied_thresholds = [
        threshold for score, threshold in scored if np.isclose(score, best_f1)
    ]
    selected = min(tied_thresholds, key=lambda value: (abs(value - 0.5), -value))
    return selected, "selected_max_validation_f1"


def _analyze_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    per_class: dict[str, dict[str, Any]] = {}
    selected_thresholds: dict[str, float] = {}
    default_values: dict[str, list[float | None]] = {
        key: []
        for key in (
            "precision",
            "recall",
            "f1",
            "specificity",
            "accuracy",
            "roc_auc",
            "average_precision",
        )
    }
    selected_values: dict[str, list[float | None]] = {
        key: [] for key in default_values
    }

    for index, label in enumerate(XRAY_LABELS):
        label_targets = targets[:, index]
        label_probabilities = probabilities[:, index]
        selected_threshold, status = _select_f1_threshold(
            label_targets, label_probabilities
        )
        default_metrics = _classification_metrics(
            label_targets, label_probabilities, 0.5
        )
        selected_metrics = _classification_metrics(
            label_targets, label_probabilities, selected_threshold
        )
        selected_metrics["selection_status"] = status
        per_class[label] = {
            "positive_validation_cases": int(np.count_nonzero(label_targets)),
            "default_0_5": default_metrics,
            "selected": selected_metrics,
        }
        selected_thresholds[label] = selected_threshold
        for key in default_values:
            default_values[key].append(default_metrics[key])
            selected_values[key].append(selected_metrics[key])

    def defined_mean(values: list[float | None]) -> float | None:
        defined = [value for value in values if value is not None]
        return sum(defined) / len(defined) if defined else None

    return {
        "method": THRESHOLD_SELECTION_METHOD,
        "validation_sample_count": int(targets.shape[0]),
        "default_threshold": 0.5,
        "clinical_validation": (
            "Not clinically validated; preliminary research metrics only."
        ),
        "per_class": per_class,
        "macro_average": {
            "default_0_5": {
                key: defined_mean(values) for key, values in default_values.items()
            },
            "selected": {
                key: defined_mean(values) for key, values in selected_values.items()
            },
        },
        "selected_thresholds": selected_thresholds,
    }


def _average_precision(targets: np.ndarray, scores: np.ndarray) -> float | None:
    binary_targets = np.asarray(targets, dtype=bool)
    score_values = np.asarray(scores, dtype=np.float64)
    positive_count = int(binary_targets.sum())
    if not positive_count:
        return None

    order = np.argsort(-score_values, kind="mergesort")
    sorted_scores = score_values[order]
    sorted_targets = binary_targets[order]
    cumulative_true_positives = 0
    average_precision = 0.0
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        group_true_positives = int(sorted_targets[start:end].sum())
        cumulative_true_positives += group_true_positives
        recall_increment = group_true_positives / positive_count
        precision_at_group = cumulative_true_positives / end
        average_precision += recall_increment * precision_at_group
        start = end
    return float(average_precision)


def _collect_predictions(
    model: nn.Module,
    data_loader: DataLoader[tuple[Tensor, Tensor]],
) -> tuple[np.ndarray, np.ndarray]:
    all_targets: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for images, labels in data_loader:
            logits = model(images.to("cpu"))
            if logits.shape != labels.shape or logits.shape[1] != len(XRAY_LABELS):
                raise TrainingError(
                    "DenseNet121 logits and targets must have the same 14-label shape."
                )
            if not torch.isfinite(logits).all():
                raise TrainingError("Model produced non-finite evaluation logits.")
            all_targets.append(labels.numpy())
            all_probabilities.append(torch.sigmoid(logits).numpy())
    if not all_targets:
        raise TrainingError("Cannot evaluate an empty data split.")
    return (
        np.concatenate(all_targets, axis=0),
        np.concatenate(all_probabilities, axis=0),
    )


def _validation_loss(
    model: nn.Module,
    data_loader: DataLoader[tuple[Tensor, Tensor]],
    positive_weights: Tensor,
) -> float:
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weights)
    loss_total = 0.0
    sample_count = 0
    model.eval()
    with torch.inference_mode():
        for images, labels in data_loader:
            logits = model(images.to("cpu"))
            if logits.shape != labels.shape or logits.shape[1] != len(XRAY_LABELS):
                raise TrainingError(
                    "DenseNet121 logits and targets must have the same 14-label shape."
                )
            if not torch.isfinite(logits).all():
                raise TrainingError("Model produced non-finite validation logits.")
            count = labels.size(0)
            loss_total += criterion(logits, labels).item() * count
            sample_count += count
    if not sample_count:
        raise TrainingError("Cannot calculate validation loss for an empty split.")
    return loss_total / sample_count


CALIBRATION_MIN_CASES_PER_CLASS = 10
CALIBRATION_THRESHOLD_MIN = 0.1
CALIBRATION_THRESHOLD_MAX = 0.9


def _select_calibration_threshold(
    targets: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, str]:
    actual = np.asarray(targets, dtype=bool)
    positives = int(np.count_nonzero(actual))
    negatives = len(actual) - positives
    if min(positives, negatives) < CALIBRATION_MIN_CASES_PER_CLASS:
        return 0.5, "default_due_to_low_calibration_support"

    bounded_probabilities = probabilities[
        (probabilities >= CALIBRATION_THRESHOLD_MIN)
        & (probabilities <= CALIBRATION_THRESHOLD_MAX)
    ]
    candidates = np.unique(
        np.concatenate(
            (
                np.asarray(
                    [
                        CALIBRATION_THRESHOLD_MIN,
                        0.5,
                        CALIBRATION_THRESHOLD_MAX,
                    ]
                ),
                bounded_probabilities,
            )
        )
    )
    order = np.argsort(-probabilities, kind="mergesort")
    sorted_scores = probabilities[order]
    cumulative_true_positives = np.cumsum(actual[order], dtype=np.int64)
    scored: list[tuple[float, float]] = []
    for candidate in candidates:
        predicted_count = int(
            np.searchsorted(-sorted_scores, -candidate, side="right")
        )
        true_positives = (
            int(cumulative_true_positives[predicted_count - 1])
            if predicted_count
            else 0
        )
        denominator = predicted_count + positives
        scored.append((2 * true_positives / denominator, float(candidate)))
    best_f1 = max(score for score, _ in scored)
    tied_thresholds = [
        threshold for score, threshold in scored if np.isclose(score, best_f1)
    ]
    selected = min(tied_thresholds, key=lambda value: (abs(value - 0.5), -value))
    return selected, "selected_max_calibration_f1"


def _analyze_calibration_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    per_class: dict[str, dict[str, Any]] = {}
    thresholds: dict[str, float] = {}
    macro_keys = (
        "precision",
        "recall",
        "f1",
        "specificity",
        "accuracy",
        "roc_auc",
        "average_precision",
    )
    default_values: dict[str, list[float | None]] = {
        key: [] for key in macro_keys
    }
    selected_values: dict[str, list[float | None]] = {
        key: [] for key in macro_keys
    }
    for index, label in enumerate(XRAY_LABELS):
        label_targets = targets[:, index]
        label_probabilities = probabilities[:, index]
        selected_threshold, status = _select_calibration_threshold(
            label_targets, label_probabilities
        )
        default_metrics = _classification_metrics(
            label_targets, label_probabilities, 0.5
        )
        selected_metrics = _classification_metrics(
            label_targets, label_probabilities, selected_threshold
        )
        selected_metrics["selection_status"] = status
        positive_cases = int(np.count_nonzero(label_targets))
        per_class[label] = {
            "positive_cases": positive_cases,
            "negative_cases": int(len(label_targets) - positive_cases),
            "default_0_5": default_metrics,
            "selected": selected_metrics,
        }
        thresholds[label] = selected_threshold
        for key in macro_keys:
            default_values[key].append(default_metrics[key])
            selected_values[key].append(selected_metrics[key])

    def defined_mean(values: list[float | None]) -> float | None:
        defined = [value for value in values if value is not None]
        return sum(defined) / len(defined) if defined else None

    return {
        "method": (
            "Per-label F1 maximization on calibration data, with thresholds "
            "restricted to [0.1, 0.9]; classes with fewer than "
            f"{CALIBRATION_MIN_CASES_PER_CLASS} positives or negatives retain 0.5."
        ),
        "sample_count": int(targets.shape[0]),
        "minimum_cases_per_class": CALIBRATION_MIN_CASES_PER_CLASS,
        "threshold_bounds": [
            CALIBRATION_THRESHOLD_MIN,
            CALIBRATION_THRESHOLD_MAX,
        ],
        "clinical_validation": (
            "Not clinically validated; calibration metrics are research-only."
        ),
        "per_class": per_class,
        "macro_average": {
            "default_0_5": {
                key: defined_mean(values) for key, values in default_values.items()
            },
            "selected": {
                key: defined_mean(values) for key, values in selected_values.items()
            },
        },
        "selected_thresholds": thresholds,
    }


def _evaluate_frozen_thresholds(
    targets: np.ndarray,
    probabilities: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    threshold_values = np.asarray(
        [thresholds[label] for label in XRAY_LABELS], dtype=np.float64
    )
    actual = np.asarray(targets, dtype=bool)
    predictions = np.asarray(probabilities, dtype=np.float64) >= threshold_values
    per_class: dict[str, dict[str, int | float | None]] = {}
    macro_keys = (
        "precision",
        "recall",
        "f1",
        "specificity",
        "accuracy",
        "roc_auc",
        "average_precision",
    )
    macro_values: dict[str, list[float | None]] = {
        key: [] for key in macro_keys
    }
    for index, label in enumerate(XRAY_LABELS):
        metrics = _classification_metrics(
            actual[:, index], probabilities[:, index], threshold_values[index]
        )
        positives = int(np.count_nonzero(actual[:, index]))
        metrics["positive_cases"] = positives
        metrics["negative_cases"] = int(len(actual) - positives)
        per_class[label] = metrics
        for key in macro_keys:
            macro_values[key].append(metrics[key])

    tp = int(np.count_nonzero(predictions & actual))
    fp = int(np.count_nonzero(predictions & ~actual))
    tn = int(np.count_nonzero(~predictions & ~actual))
    fn = int(np.count_nonzero(~predictions & actual))
    micro_metrics = _metrics_from_confusion(tp, fp, tn, fn)
    flattened_targets = actual.reshape(-1)
    flattened_probabilities = np.asarray(probabilities).reshape(-1)
    micro_metrics["roc_auc"] = _binary_auc(
        flattened_targets, flattened_probabilities
    )
    micro_metrics["average_precision"] = _average_precision(
        flattened_targets, flattened_probabilities
    )

    def defined_mean(values: list[float | None]) -> float | None:
        defined = [value for value in values if value is not None]
        return sum(defined) / len(defined) if defined else None

    return {
        "sample_count": int(actual.shape[0]),
        "label_observation_count": int(actual.size),
        "per_class": per_class,
        "macro_average": {
            key: defined_mean(values) for key, values in macro_values.items()
        },
        "micro_average": micro_metrics,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binary_auc(targets: np.ndarray, scores: np.ndarray) -> float | None:
    binary_targets = np.asarray(targets, dtype=bool)
    score_values = np.asarray(scores, dtype=np.float64)
    positive_count = int(binary_targets.sum())
    negative_count = len(binary_targets) - positive_count
    if not positive_count or not negative_count:
        return None

    order = np.argsort(score_values, kind="mergesort")
    sorted_scores = score_values[order]
    ranks = np.empty(len(order), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end

    positive_rank_sum = ranks[binary_targets].sum()
    auc = (
        positive_rank_sum - positive_count * (positive_count + 1) / 2
    ) / (positive_count * negative_count)
    return float(auc)


def _select_subset(
    records: list[ImageRecord],
    sample_count: int | None,
    split: str,
    seed: int,
) -> list[ImageRecord]:
    if sample_count is None:
        return records
    if sample_count < 1:
        raise TrainingError(f"The {split} subset size must be at least 1.")
    if sample_count > len(records):
        raise TrainingError(
            f"Requested {sample_count} {split} images, but the manifest contains "
            f"only {len(records)}."
        )
    return random.Random(seed).sample(records, sample_count)


def _select_patient_subset(
    records: list[ImageRecord],
    maximum_images: int,
    split: str,
    seed: int,
    excluded_patients: set[str] | None = None,
) -> list[ImageRecord]:
    if maximum_images < 1:
        raise TrainingError(f"The {split} subset size must be at least 1.")
    excluded = excluded_patients or set()
    patient_records: dict[str, list[ImageRecord]] = {}
    for record in records:
        if record.patient_id not in excluded:
            patient_records.setdefault(record.patient_id, []).append(record)
    patient_ids = sorted(patient_records)
    random.Random(seed).shuffle(patient_ids)

    selected_patients: set[str] = set()
    selected_count = 0
    for patient_id in patient_ids:
        patient_count = len(patient_records[patient_id])
        if selected_count + patient_count <= maximum_images:
            selected_patients.add(patient_id)
            selected_count += patient_count
        if selected_count == maximum_images:
            break
    if not selected_patients:
        raise TrainingError(f"No patient-separated images are available for {split}.")
    return [record for record in records if record.patient_id in selected_patients]


def _partition_summary(records: list[ImageRecord]) -> dict[str, Any]:
    labels = np.asarray([record.labels for record in records], dtype=np.int64)
    return {
        "image_count": len(records),
        "patient_count": len({record.patient_id for record in records}),
        "positive_counts": {
            label: int(labels[:, index].sum())
            for index, label in enumerate(XRAY_LABELS)
        },
    }


def run_training(
    dataset_dir: Path,
    model_dir: Path,
    output_dir: Path,
    temp_dir: Path,
    epochs: int,
    batch_size: int,
    train_samples: int | None = None,
    validation_samples: int | None = None,
    learning_rate: float = 1e-4,
    seed: int = 42,
    pretrained_weights_path: Path | None = None,
) -> dict[str, Any]:
    if epochs < 1:
        raise TrainingError("Epoch count must be at least 1.")
    if batch_size < 1:
        raise TrainingError("Batch size must be at least 1.")
    if learning_rate <= 0:
        raise TrainingError("Learning rate must be greater than 0.")

    try:
        for directory in (model_dir / "xray", output_dir / "xray", temp_dir):
            directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise TrainingError(f"Could not prepare training storage on the configured drive: {exc}") from exc
    os.environ["TMP"] = str(temp_dir)
    os.environ["TEMP"] = str(temp_dir)
    tempfile.tempdir = str(temp_dir)

    splits = load_manifest(dataset_dir)
    selected_train = _select_subset(splits["train"], train_samples, "training", seed)
    selected_validation = _select_subset(
        splits["val"], validation_samples, "validation", seed + 1
    )
    if {record.patient_id for record in selected_train} & {
        record.patient_id for record in selected_validation
    }:
        raise TrainingError("Selected training and validation subsets share patients.")
    positive_weights = _compute_positive_weights(selected_train)
    train_dataset = XRayDataset(selected_train)
    validation_dataset = XRayDataset(selected_validation)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    checkpoint_path = model_dir / "xray" / f"densenet121_{timestamp}.pth"
    metrics_path = output_dir / "xray" / f"metrics_{timestamp}.json"
    if checkpoint_path.exists() or metrics_path.exists():
        raise TrainingError(
            "Refusing to overwrite existing experiment output; retry to generate new paths."
        )
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    model = build_model(pretrained_weights_path)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weights)
    history: list[dict[str, float | int]] = []
    started_at = time.monotonic()

    logger.info(
        "Starting CPU DenseNet121 training: %d train images, %d validation images, "
        "%d epochs, batch size %d, learning rate %g, seed %d.",
        len(train_dataset),
        len(validation_dataset),
        epochs,
        batch_size,
        learning_rate,
        seed,
    )
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0.0
        sample_count = 0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to("cpu"))
            if logits.shape != labels.shape or logits.shape[1] != len(XRAY_LABELS):
                raise TrainingError(
                    "DenseNet121 logits and targets must have the same 14-label shape."
                )
            if not torch.isfinite(logits).all():
                raise TrainingError("Model produced non-finite training logits.")
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            batch_count = labels.size(0)
            loss_total += loss.item() * batch_count
            sample_count += batch_count

        training_loss = loss_total / sample_count
        validation_metrics = _evaluate(
            model, validation_loader, positive_weights=positive_weights
        )
        history.append(
            {
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_loss": validation_metrics["loss"],
            }
        )
        logger.info(
            "Epoch %d/%d - training loss: %.6f - validation loss: %.6f",
            epoch,
            epochs,
            training_loss,
            validation_metrics["loss"],
        )
    threshold_analysis = validation_metrics["threshold_analysis"]
    thresholds = threshold_analysis["selected_thresholds"]
    threshold_json_path, threshold_csv_path = _save_threshold_reports(
        threshold_analysis, output_dir, timestamp
    )
    _save_checkpoint(
        model,
        optimizer,
        checkpoint_path,
        epochs,
        epochs,
        batch_size,
        learning_rate,
        seed,
        len(train_dataset),
        len(validation_dataset),
        thresholds=thresholds,
        positive_weights=positive_weights.tolist(),
        pretrained_weights_path=pretrained_weights_path,
    )

    result = {
        "status": "completed",
        "model_name": "DenseNet121",
        "modality": "xray",
        "device": "cpu",
        "dataset_dir": str(dataset_dir),
        "train_samples": len(train_dataset),
        "validation_samples": len(validation_dataset),
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "pretrained": pretrained_weights_path is not None,
        "pretrained_weights_sha256": (
            _sha256_file(pretrained_weights_path)
            if pretrained_weights_path is not None
            else None
        ),
        "seed": seed,
        "image_size": list(IMAGE_SIZE),
        "num_workers": 0,
        "checkpoint": str(checkpoint_path),
        "threshold_report_json": str(threshold_json_path),
        "threshold_report_csv": str(threshold_csv_path),
        "imbalance_strategy": {
            "name": "per-class positive weights for BCEWithLogitsLoss",
            "formula": "clip(negative_count / positive_count, 1, 10)",
            "zero_positive_weight": 1.0,
            "maximum_weight": POSITIVE_WEIGHT_MAX,
            "weights": {
                label: float(weight)
                for label, weight in zip(
                    XRAY_LABELS, positive_weights.tolist(), strict=True
                )
            },
        },
        "elapsed_seconds": time.monotonic() - started_at,
        "history": history,
        "evaluation": validation_metrics,
    }
    _atomic_json_save(result, metrics_path)
    logger.info("Training completed. Checkpoint: %s", checkpoint_path)
    logger.info("Evaluation metrics saved to %s", metrics_path)
    return result


def run_research_experiment(
    dataset_dir: Path,
    model_dir: Path,
    output_dir: Path,
    temp_dir: Path,
    epochs: int,
    batch_size: int,
    train_samples: int,
    validation_samples: int,
    calibration_samples: int,
    learning_rate: float,
    seed: int,
    evaluate_test: bool,
    pretrained_weights_path: Path | None = None,
) -> dict[str, Any]:
    if not 1 <= epochs <= 5:
        raise TrainingError("Research experiment epochs must be between 1 and 5.")
    if batch_size != 4:
        raise TrainingError("The bounded research experiment requires batch size 4.")
    if not 1 <= train_samples <= 5000:
        raise TrainingError("Research training subset must contain at most 5,000 images.")
    if not 1 <= validation_samples <= 500:
        raise TrainingError("Model-validation subset must contain at most 500 images.")
    if not 1 <= calibration_samples <= 500:
        raise TrainingError("Calibration subset must contain at most 500 images.")
    if learning_rate <= 0:
        raise TrainingError("Learning rate must be greater than 0.")

    try:
        for directory in (model_dir / "xray", output_dir / "xray", temp_dir):
            directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise TrainingError(
            f"Could not prepare research output storage: {exc}"
        ) from exc
    os.environ["TMP"] = str(temp_dir)
    os.environ["TEMP"] = str(temp_dir)
    tempfile.tempdir = str(temp_dir)

    splits = load_manifest(dataset_dir, splits_to_load={"train", "val"})
    selected_train = _select_patient_subset(
        splits["train"], train_samples, "training", seed
    )
    selected_validation = _select_patient_subset(
        splits["val"], validation_samples, "model-validation", seed + 1
    )
    validation_patients = {record.patient_id for record in selected_validation}
    selected_calibration = _select_patient_subset(
        splits["val"],
        calibration_samples,
        "calibration",
        seed + 2,
        excluded_patients=validation_patients,
    )
    train_patients = {record.patient_id for record in selected_train}
    calibration_patients = {record.patient_id for record in selected_calibration}
    if (
        train_patients & validation_patients
        or train_patients & calibration_patients
        or validation_patients & calibration_patients
    ):
        raise TrainingError(
            "Training, model-validation, and calibration subsets share patients."
        )

    partition_summary = {
        "training": _partition_summary(selected_train),
        "model_validation": _partition_summary(selected_validation),
        "calibration": _partition_summary(selected_calibration),
    }
    positive_weights = _compute_positive_weights(selected_train)
    train_loader = DataLoader(
        XRayDataset(selected_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
    )
    validation_loader = DataLoader(
        XRayDataset(selected_validation),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    calibration_loader = DataLoader(
        XRayDataset(selected_calibration),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    checkpoint_path = model_dir / "xray" / f"densenet121_best_{timestamp}.pth"
    metrics_path = output_dir / "xray" / f"metrics_{timestamp}.json"
    calibration_json_path = output_dir / "xray" / f"calibration_{timestamp}.json"
    calibration_csv_path = output_dir / "xray" / f"calibration_{timestamp}.csv"
    planned_paths = (
        checkpoint_path,
        metrics_path,
        calibration_json_path,
        calibration_csv_path,
        output_dir / "xray" / f"test_metrics_{timestamp}.json",
        output_dir / "xray" / f"test_metrics_{timestamp}.csv",
    )
    if any(path.exists() for path in planned_paths):
        raise TrainingError("Refusing to overwrite an existing research output.")

    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    model = build_model(pretrained_weights_path)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weights)
    history: list[dict[str, float | int]] = []
    best_validation_loss = float("inf")
    best_epoch = 0
    best_model_state: dict[str, Tensor] | None = None
    best_optimizer_state: dict[str, Any] | None = None
    started_at = time.monotonic()

    logger.info(
        "Starting patient-separated CPU research run: train=%d, model-validation=%d, "
        "calibration=%d, epochs=%d, batch=%d, learning rate=%g, seed=%d.",
        len(selected_train),
        len(selected_validation),
        len(selected_calibration),
        epochs,
        batch_size,
        learning_rate,
        seed,
    )
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0.0
        sample_count = 0
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to("cpu"))
            if logits.shape != labels.shape or logits.shape[1] != len(XRAY_LABELS):
                raise TrainingError(
                    "DenseNet121 logits and targets must have the same 14-label shape."
                )
            if not torch.isfinite(logits).all():
                raise TrainingError("Model produced non-finite training logits.")
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise TrainingError("Model produced a non-finite training loss.")
            loss.backward()
            optimizer.step()
            count = labels.size(0)
            loss_total += loss.item() * count
            sample_count += count

        training_loss = loss_total / sample_count
        validation_loss = _validation_loss(
            model, validation_loader, positive_weights
        )
        history.append(
            {
                "epoch": epoch,
                "training_loss": training_loss,
                "validation_loss": validation_loss,
            }
        )
        logger.info(
            "Epoch %d/%d - training loss: %.6f - model-validation loss: %.6f",
            epoch,
            epochs,
            training_loss,
            validation_loss,
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_model_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
            best_optimizer_state = copy.deepcopy(optimizer.state_dict())

    if best_model_state is None or best_optimizer_state is None:
        raise TrainingError("No best model state was captured during training.")
    model.load_state_dict(best_model_state)
    optimizer.load_state_dict(best_optimizer_state)
    training_seconds = time.monotonic() - started_at

    calibration_targets, calibration_probabilities = _collect_predictions(
        model, calibration_loader
    )
    calibration_analysis = _analyze_calibration_thresholds(
        calibration_targets, calibration_probabilities
    )
    calibration_json_path, calibration_csv_path = _save_calibration_reports(
        calibration_analysis, output_dir, timestamp
    )
    thresholds = calibration_analysis["selected_thresholds"]

    training_config_extra = {
        "best_epoch": best_epoch,
        "best_model_validation_loss": best_validation_loss,
        "calibration_samples": len(selected_calibration),
        "partition_patient_counts": {
            name: summary["patient_count"]
            for name, summary in partition_summary.items()
        },
        "threshold_source": "separate patient-disjoint calibration subset",
    }
    _save_checkpoint(
        model,
        optimizer,
        checkpoint_path,
        best_epoch,
        epochs,
        batch_size,
        learning_rate,
        seed,
        len(selected_train),
        len(selected_validation),
        thresholds=thresholds,
        positive_weights=positive_weights.tolist(),
        model_state_dict=best_model_state,
        optimizer_state_dict=best_optimizer_state,
        training_config_extra=training_config_extra,
        status="best_epoch_selected_and_calibrated",
        pretrained_weights_path=pretrained_weights_path,
    )
    from .inference import load_xray_checkpoint

    frozen_model, frozen_thresholds = load_xray_checkpoint(checkpoint_path)
    saved_calibration = json.loads(
        calibration_json_path.read_text(encoding="utf-8")
    )
    if frozen_thresholds != saved_calibration["selected_thresholds"]:
        raise TrainingError(
            "Frozen checkpoint thresholds do not match the calibration report."
        )
    validation_image_record = selected_validation[0]
    with Image.open(validation_image_record.image_path) as validation_image:
        validation_tensor = preprocess_xray_pil(validation_image).unsqueeze(0)
    with torch.inference_mode():
        validation_logits = frozen_model(validation_tensor.to("cpu"))
        validation_probabilities = torch.sigmoid(validation_logits)
    if (
        validation_probabilities.shape != (1, len(XRAY_LABELS))
        or not torch.isfinite(validation_probabilities).all()
    ):
        raise TrainingError("Frozen checkpoint validation inference failed verification.")
    model = frozen_model
    checkpoint_hash = _sha256_file(checkpoint_path)

    result: dict[str, Any] = {
        "status": "checkpoint_frozen",
        "model_name": "DenseNet121",
        "modality": "xray",
        "device": "cpu",
        "dataset_dir": str(dataset_dir),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_model_validation_loss": best_validation_loss,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "pretrained": pretrained_weights_path is not None,
        "pretrained_weights_sha256": (
            _sha256_file(pretrained_weights_path)
            if pretrained_weights_path is not None
            else None
        ),
        "seed": seed,
        "image_size": list(IMAGE_SIZE),
        "num_workers": 0,
        "partitions": partition_summary,
        "patient_overlap": False,
        "imbalance_strategy": {
            "name": "BCEWithLogitsLoss per-class positive weights",
            "formula": "clip(negative_count / positive_count, 1, 10)",
            "zero_positive_weight": 1.0,
            "weights": {
                label: float(weight)
                for label, weight in zip(
                    XRAY_LABELS, positive_weights.tolist(), strict=True
                )
            },
        },
        "history": history,
        "training_seconds": training_seconds,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_reloaded": True,
        "calibration_thresholds_verified": True,
        "validation_inference": {
            "image": str(validation_image_record.image_path),
            "output_shape": list(validation_probabilities.shape),
            "finite_probabilities": True,
        },
        "metrics": str(metrics_path),
        "calibration_report_json": str(calibration_json_path),
        "calibration_report_csv": str(calibration_csv_path),
        "calibration": calibration_analysis,
        "thresholds_frozen_before_test": True,
    }
    _atomic_json_save(result, metrics_path)
    logger.info(
        "Best checkpoint frozen at epoch %d: %s", best_epoch, checkpoint_path
    )
    if not evaluate_test:
        return result

    # Official test records are first loaded after the calibrated checkpoint is frozen.
    test_records = load_manifest(
        dataset_dir, splits_to_load={"test"}
    )["test"]
    test_patient_ids = {record.patient_id for record in test_records}
    if test_patient_ids & (train_patients | validation_patients | calibration_patients):
        raise TrainingError(
            "Official test patients overlap a training, validation, or calibration patient."
        )
    test_summary = _partition_summary(test_records)
    test_loader = DataLoader(
        XRayDataset(test_records),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    test_started_at = time.monotonic()
    test_targets, test_probabilities = _collect_predictions(model, test_loader)
    test_metrics = _evaluate_frozen_thresholds(
        test_targets, test_probabilities, thresholds
    )
    test_seconds = time.monotonic() - test_started_at
    test_report = {
        "status": "completed",
        "modality": "xray",
        "device": "cpu",
        "clinical_validation": (
            "Not clinically validated; official test results are research-only."
        ),
        "test_split": "official NIH test",
        "test_evaluation_passes": 1,
        "test_data_used_before_checkpoint_freeze": False,
        "thresholds_frozen_before_test": True,
        "test_image_count": test_summary["image_count"],
        "test_patient_count": test_summary["patient_count"],
        "test_positive_counts": test_summary["positive_counts"],
        "test_evaluation_seconds": test_seconds,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "calibration_report_json": str(calibration_json_path),
        "calibration_report_sha256": _sha256_file(calibration_json_path),
        "thresholds": thresholds,
        "evaluation": test_metrics,
    }
    test_json_path, test_csv_path = _save_test_reports(
        test_report, output_dir, timestamp
    )
    result["status"] = "completed"
    result["test_report_json"] = str(test_json_path)
    result["test_report_csv"] = str(test_csv_path)
    result["test_evaluation_seconds"] = test_seconds
    result["official_test_evaluation_passes"] = 1
    _atomic_json_save(result, metrics_path)
    logger.info(
        "Single official test evaluation completed: %d images, %.2f seconds. "
        "Reports: %s, %s",
        test_summary["image_count"],
        test_seconds,
        test_json_path,
        test_csv_path,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RadiaSense model training")
    parser.add_argument("--dataset", default=settings.training_dataset_dir)
    parser.add_argument("--modality", choices=["xray"], default="xray")
    parser.add_argument("--epochs", type=int, default=settings.training_epochs)
    parser.add_argument("--batch-size", type=int, default=settings.training_batch_size)
    parser.add_argument("--train-samples", type=int)
    parser.add_argument("--validation-samples", type=int)
    parser.add_argument("--calibration-samples", type=int)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--imagenet-weights",
        type=Path,
        help=(
            "Optional local official DenseNet121 IMAGENET1K_V1 .pth file. "
            "The file must match torchvision's published SHA-256 prefix; no download occurs."
        ),
    )
    args = parser.parse_args(argv)
    try:
        dataset_dir = Path(args.dataset).expanduser().resolve()
        output_dir = Path(settings.training_output_dir).expanduser().resolve()
        model_dir = Path(settings.model_dir).expanduser().resolve()
        temp_dir = Path(settings.training_temp_dir).expanduser().resolve()
        log_dir = output_dir / "xray"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / (
            f"training_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.log"
        )
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            handlers=[
                logging.FileHandler(log_path, encoding="utf-8"),
                logging.StreamHandler(),
            ],
            force=True,
        )
        if args.calibration_samples is not None:
            result = run_research_experiment(
                dataset_dir=dataset_dir,
                model_dir=model_dir,
                output_dir=output_dir,
                temp_dir=temp_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                train_samples=(
                    5000 if args.train_samples is None else args.train_samples
                ),
                validation_samples=(
                    500
                    if args.validation_samples is None
                    else args.validation_samples
                ),
                calibration_samples=args.calibration_samples,
                learning_rate=args.learning_rate,
                seed=args.seed,
                evaluate_test=args.evaluate_test,
                pretrained_weights_path=args.imagenet_weights,
            )
        else:
            if args.evaluate_test:
                raise TrainingError(
                    "--evaluate-test requires --calibration-samples for a frozen model."
                )
            result = run_training(
                dataset_dir=dataset_dir,
                model_dir=model_dir,
                output_dir=output_dir,
                temp_dir=temp_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                train_samples=args.train_samples,
                validation_samples=args.validation_samples,
                learning_rate=args.learning_rate,
                seed=args.seed,
                pretrained_weights_path=args.imagenet_weights,
            )
    except (TrainingError, OSError, MemoryError, RuntimeError) as exc:
        message = str(exc)
        if isinstance(exc, (MemoryError, RuntimeError)) and any(
            phrase in message.lower()
            for phrase in (
                "out of memory",
                "can't allocate memory",
                "cannot allocate memory",
                "not enough memory",
                "allocation failed",
            )
        ):
            message = (
                "CPU memory was exhausted. Reduce --batch-size or resize the source images. "
                f"Details: {message}"
            )
        if logger.hasHandlers():
            logger.exception("Training failed: %s", message)
        else:
            print(f"Training failed: {message}", file=os.sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
