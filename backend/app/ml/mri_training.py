"""Separate supervised training pipeline for four-class brain MRI classification."""
import argparse
import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .mri_model import FORMAT_VERSION, MRI_LABELS, build_mri_model, preprocess_mri_pil


CLASS_DIR_MAP = {
    "glioma": "Glioma",
    "glioma_tumor": "Glioma",
    "meningioma": "Meningioma",
    "meningioma_tumor": "Meningioma",
    "pituitary": "Pituitary tumor",
    "pituitary_tumor": "Pituitary tumor",
    "notumor": "No tumor",
    "no_tumor": "No tumor",
    "normal": "No tumor",
}


class MriTrainingError(ValueError):
    pass


class MRIDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label = self.records[index]
        with Image.open(path) as image:
            tensor = preprocess_mri_pil(image)
        return tensor, torch.tensor(label, dtype=torch.long)


def map_mri_class_name(name: str) -> str:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in CLASS_DIR_MAP:
        raise MriTrainingError(
            f"Unknown MRI class directory '{name}'. No silent label mapping is permitted."
        )
    return CLASS_DIR_MAP[key]


def load_mri_manifest(dataset_dir: Path, seed: int = 42) -> dict[str, list[tuple[Path, int]]]:
    root = Path(dataset_dir).resolve()
    records = []
    for split_name in ("Training", "Testing", "train", "test", "val", "validation"):
        split_dir = root / split_name
        if not split_dir.is_dir():
            continue
        normalized_split = "train" if split_name.lower() == "training" else (
            "val" if split_name.lower() in {"val", "validation"} else "test"
        )
        for class_dir in sorted(split_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            label_name = map_mri_class_name(class_dir.name)
            label_index = MRI_LABELS.index(label_name)
            for image_path in sorted(
                path for path in class_dir.iterdir()
                if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
            ):
                records.append((normalized_split, image_path, label_index))

    manifest = root / "labels.csv"
    if manifest.is_file():
        records = []
        with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"image_path", "label", "split"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise MriTrainingError("labels.csv requires image_path, label, and split columns.")
            for row in reader:
                split = row["split"].strip().lower()
                split = "val" if split == "validation" else split
                if split not in {"train", "val", "test"}:
                    raise MriTrainingError(f"Unsupported split: {split}")
                label_name = map_mri_class_name(row["label"])
                image_path = (root / row["image_path"]).resolve()
                try:
                    image_path.relative_to(root)
                except ValueError as exc:
                    raise MriTrainingError("labels.csv image path escapes the dataset.") from exc
                if not image_path.is_file():
                    raise MriTrainingError(f"Missing MRI image: {image_path}")
                records.append((split, image_path, MRI_LABELS.index(label_name)))

    if not records:
        raise MriTrainingError(
            "No MRI images found. Use Training/<class>/ and Testing/<class>/ or labels.csv."
        )
    splits = {"train": [], "val": [], "test": []}
    for split, path, label in records:
        splits[split if split in splits else "train"].append((path, label))
    if not splits["train"] or not splits["val"] and not splits["test"]:
        raise MriTrainingError("MRI dataset must contain a training split and a validation/test split.")
    if not splits["val"] and splits["test"]:
        splits["val"] = splits["test"]
    return splits


def build_mri_model_for_training(pretrained: bool = False):
    return build_mri_model(pretrained=pretrained)


def train_mri(
    dataset_dir: Path,
    model_dir: Path,
    output_dir: Path,
    epochs: int = 10,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    seed: int = 42,
):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)

    splits = load_mri_manifest(dataset_dir, seed)
    train_records = splits["train"]
    val_records = splits["val"]
    counts = np.bincount([label for _, label in train_records], minlength=len(MRI_LABELS))
    weights = len(train_records) / (len(MRI_LABELS) * np.maximum(counts, 1))
    class_weights = torch.tensor(weights, dtype=torch.float32)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        MRIDataset(train_records),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    val_loader = DataLoader(MRIDataset(val_records), batch_size=batch_size, shuffle=False, num_workers=0)
    model = build_mri_model(pretrained=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(targets)
        train_loss = running_loss / len(train_records)

        model.eval()
        val_targets = []
        val_predictions = []
        val_probabilities = []
        val_loss = 0.0
        with torch.inference_mode():
            for images, targets in val_loader:
                logits = model(images)
                val_loss += float(criterion(logits, targets).item()) * len(targets)
                probabilities = torch.softmax(logits, dim=1)
                val_targets.extend(targets.tolist())
                val_predictions.extend(probabilities.argmax(dim=1).tolist())
                val_probabilities.extend(probabilities.tolist())
        val_loss /= len(val_records)
        matrix = np.zeros((4, 4), dtype=int)
        for actual, predicted in zip(val_targets, val_predictions):
            matrix[actual, predicted] += 1
        accuracy = float(sum(actual == predicted for actual, predicted in zip(val_targets, val_predictions)) / len(val_targets))
        report = {}
        aucs = []
        for index, label in enumerate(MRI_LABELS):
            tp = int(matrix[index, index])
            fp = int(matrix[:, index].sum() - tp)
            fn = int(matrix[index, :].sum() - tp)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            report[label] = {
                "precision": precision,
                "recall": recall,
                "f1-score": f1,
                "support": int(matrix[index, :].sum()),
            }
            positives = np.asarray([target == index for target in val_targets], dtype=int)
            scores = np.asarray(val_probabilities)[:, index]
            if positives.min() != positives.max():
                order = np.argsort(-scores)
                ranked = positives[order]
                cumulative_tp = np.cumsum(ranked)
                cumulative_fp = np.cumsum(1 - ranked)
                tpr = cumulative_tp / max(cumulative_tp[-1], 1)
                fpr = cumulative_fp / max(cumulative_fp[-1], 1)
                aucs.append(float(np.trapz(np.r_[0, tpr], np.r_[0, fpr])))
            else:
                aucs.append(float("nan"))
        valid_aucs = [value for value in aucs if np.isfinite(value)]
        auc = float(sum(valid_aucs) / len(valid_aucs)) if valid_aucs else None
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": accuracy,
            "macro_auc": auc,
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
        })

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    checkpoint_name = f"resnet18-mri-{timestamp}.pth"
    checkpoint_path = model_dir / checkpoint_name
    model.eval()
    checkpoint = {
        "format_version": FORMAT_VERSION,
        "model_name": "ResNet18",
        "architecture": "resnet18",
        "modality": "mri",
        "labels": list(MRI_LABELS),
        "num_classes": len(MRI_LABELS),
        "preprocessing": {
            "image_size": [224, 224],
            "mean": list((0.485, 0.456, 0.406)),
            "std": list((0.229, 0.224, 0.225)),
            "color_mode": "RGB",
        },
        "model_state_dict": model.state_dict(),
        "training": {
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "device": "cpu",
            "class_weights": class_weights.tolist(),
        },
    }
    torch.save(checkpoint, checkpoint_path)
    history_path = output_dir / f"mri-training-history-{timestamp}.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return {"checkpoint": str(checkpoint_path), "history": str(history_path), "history_data": history}


def main():
    parser = argparse.ArgumentParser(description="Train the RadiaSense MRI classifier")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model-dir", default=r"A:\RadiaSense_Data\models\mri")
    parser.add_argument("--output-dir", default=r"A:\RadiaSense_Data\outputs\mri")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = train_mri(
        Path(args.dataset), Path(args.model_dir), Path(args.output_dir),
        args.epochs, args.batch_size, args.learning_rate, args.seed,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "history_data"}))


if __name__ == "__main__":
    main()
