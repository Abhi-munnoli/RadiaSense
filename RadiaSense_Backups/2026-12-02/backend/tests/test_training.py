import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.ml.training import (
    XRAY_LABELS,
    TrainingError,
    XRayDataset,
    _save_checkpoint,
    _average_precision,
    _analyze_calibration_thresholds,
    _analyze_thresholds,
    _binary_auc,
    _compute_positive_weights,
    _evaluate_frozen_thresholds,
    _save_calibration_reports,
    _save_test_reports,
    _save_threshold_reports,
    _select_patient_subset,
    build_model,
    load_manifest,
)
from app.ml.xray_model import NO_FINDING_LABEL


def create_dataset(root, patient_ids=("train-patient", "val-patient")):
    root.mkdir()
    (root / "images").mkdir()
    headers = ["image_path", "patient_id", "split", *XRAY_LABELS, NO_FINDING_LABEL]
    with (root / "labels.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        for index, (patient_id, split) in enumerate(zip(patient_ids, ("train", "val"))):
            image_path = f"images/{index}.png"
            Image.new("L", (16, 16), 128).save(root / image_path)
            row = {
                "image_path": image_path,
                "patient_id": patient_id,
                "split": split,
                **{label: "0" for label in XRAY_LABELS},
                NO_FINDING_LABEL: "0",
            }
            writer.writerow(row)


def test_densenet121_initializes_runs_on_cpu_and_saves_label_metadata(tmp_path):
    model = build_model()
    assert XRAY_LABELS == (
        "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
        "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
        "Emphysema", "Fibrosis", "Pleural Thickening", "Hernia",
    )
    assert model.classifier.out_features == 14
    assert next(model.parameters()).device.type == "cpu"

    with torch.inference_mode():
        predictions = model(torch.zeros(1, 3, 224, 224))

    assert predictions.shape == (1, 14)
    assert predictions.device.type == "cpu"
    targets = torch.zeros((1, 14), dtype=torch.float32)
    loss = torch.nn.BCEWithLogitsLoss()(predictions, targets)
    assert torch.isfinite(loss)

    checkpoint_path = tmp_path / "synthetic-14-label.pth"
    optimizer = torch.optim.Adam(model.parameters())
    _save_checkpoint(model, optimizer, checkpoint_path, epoch=1, epochs=1, batch_size=4)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert checkpoint["labels"] == list(XRAY_LABELS)
    assert checkpoint["num_classes"] == 14
    assert checkpoint["no_finding_is_model_output"] is False
    assert checkpoint["model_config"]["image_size"] == [224, 224]
    assert checkpoint["model_config"]["output_labels"] == list(XRAY_LABELS)
    assert checkpoint["model_config"]["pretrained"] is False
    assert checkpoint["training_config"]["device"] == "cpu"
    assert checkpoint["training_config"]["learning_rate"] == 1e-4


def test_offline_verified_imagenet_features_can_initialize_model(tmp_path, monkeypatch):
    import app.ml.training as training

    reference_model = build_model()
    weights_path = tmp_path / "locally-cached-densenet.pth"
    torch.save(
        {
            f"features.{key}": value
            for key, value in reference_model.features.state_dict().items()
        },
        weights_path,
    )
    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    monkeypatch.setattr(training, "IMAGENET_DENSENET121_SHA256_PREFIX", digest[:8])

    initialized = training.build_model(weights_path)

    assert torch.equal(
        initialized.features.conv0.weight,
        reference_model.features.conv0.weight,
    )
    assert initialized.classifier.out_features == 14
    assert next(initialized.parameters()).device.type == "cpu"


def test_unverified_pretrained_file_is_rejected(tmp_path):
    from app.ml.training import TrainingError, build_model

    weights_path = tmp_path / "untrusted.h5"
    weights_path.write_bytes(b"not official DenseNet weights")

    with pytest.raises(TrainingError, match="SHA-256 prefix"):
        build_model(weights_path)


def test_subset_selection_is_deterministic_exact_and_rejects_oversize():
    from app.ml.training import ImageRecord, _select_subset

    records = [
        ImageRecord(Path(f"{index}.png"), f"patient-{index}", "train", (0.0,) * 14)
        for index in range(20)
    ]
    first = _select_subset(records, 7, "training", seed=42)
    second = _select_subset(records, 7, "training", seed=42)

    assert len(first) == 7
    assert first == second
    try:
        _select_subset(records, 21, "training", seed=42)
    except TrainingError as exc:
        assert "only 20" in str(exc)
    else:
        raise AssertionError("Oversized training subset was accepted.")


def test_patient_subset_keeps_whole_patients_and_respects_exclusions():
    from app.ml.training import ImageRecord

    records = [
        ImageRecord(
            Path(f"{patient}-{image}.png"),
            patient,
            "val",
            (0.0,) * len(XRAY_LABELS),
        )
        for patient in ("p1", "p2", "p3", "p4")
        for image in range(2)
    ]

    first = _select_patient_subset(records, 3, "calibration", 42)
    repeated = _select_patient_subset(records, 3, "calibration", 42)
    excluded = _select_patient_subset(
        records, 3, "calibration", 42, {first[0].patient_id}
    )

    assert first == repeated
    assert len(first) == 2
    assert len({record.patient_id for record in first}) == 1
    assert len(excluded) == 2
    assert excluded[0].patient_id != first[0].patient_id


def test_selected_manifest_splits_do_not_inspect_test_rows(tmp_path):
    dataset_root = tmp_path / "dataset"
    create_dataset(dataset_root)
    manifest_path = dataset_root / "labels.csv"
    with manifest_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
        headers = list(rows[0])
    test_row = {
        "image_path": "images/not-present.png",
        "patient_id": "train-patient",
        "split": "test",
        **{label: "invalid" for label in XRAY_LABELS},
        NO_FINDING_LABEL: "invalid",
    }
    with manifest_path.open("a", newline="", encoding="utf-8") as file:
        csv.DictWriter(file, fieldnames=headers).writerow(test_row)

    splits = load_manifest(dataset_root, splits_to_load={"train", "val"})

    assert set(splits) == {"train", "val"}
    assert len(splits["train"]) == len(splits["val"]) == 1


def test_manifest_loads_local_grayscale_image(tmp_path):
    dataset_root = tmp_path / "dataset"
    create_dataset(dataset_root)

    splits = load_manifest(dataset_root)
    image, labels = XRayDataset(splits["train"])[0]

    assert len(splits["train"]) == 1
    assert len(splits["val"]) == 1
    assert image.shape == (3, 224, 224)
    assert labels.shape == (14,)


def test_manifest_rejects_patient_overlap_between_splits(tmp_path):
    dataset_root = tmp_path / "dataset"
    create_dataset(dataset_root, patient_ids=("same-patient", "same-patient"))

    try:
        load_manifest(dataset_root)
    except TrainingError as exc:
        assert "multiple data splits" in str(exc)
    else:
        raise AssertionError("Patient overlap was accepted.")


def test_manifest_requires_all_fourteen_disease_columns(tmp_path):
    dataset_root = tmp_path / "dataset"
    create_dataset(dataset_root)
    manifest_path = dataset_root / "labels.csv"
    with manifest_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    headers = [
        "image_path",
        "patient_id",
        "split",
        *XRAY_LABELS[:10],
        NO_FINDING_LABEL,
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    try:
        load_manifest(dataset_root)
    except TrainingError as exc:
        assert "Emphysema" in str(exc)
    else:
        raise AssertionError("A legacy 10-label manifest was accepted.")


def test_auc_is_tie_aware_and_undefined_for_single_class():
    assert _binary_auc(
        np.array([1, 0, 1, 0]),
        np.array([0.9, 0.8, 0.7, 0.1]),
    ) == 0.75
    assert _binary_auc(
        np.array([1, 0]),
        np.array([0.5, 0.5]),
    ) == 0.5
    assert _binary_auc(
        np.array([0, 0]),
        np.array([0.1, 0.9]),
    ) is None


def test_positive_weights_use_training_counts_and_are_clipped():
    from app.ml.training import ImageRecord

    records = []
    for index in range(20):
        labels = [0.0] * len(XRAY_LABELS)
        if index == 0:
            labels[0] = 1.0
        if index < 3:
            labels[2] = 1.0
        labels[3] = 1.0
        records.append(
            ImageRecord(Path(f"{index}.png"), f"patient-{index}", "train", tuple(labels))
        )

    weights = _compute_positive_weights(records)

    assert weights.shape == (14,)
    assert weights[0].item() == 10.0
    assert weights[1].item() == 1.0
    assert weights[2].item() == pytest.approx(17 / 3)
    assert weights[3].item() == 1.0


def test_average_precision_is_tie_aware_and_undefined_without_positives():
    assert _average_precision(
        np.array([1, 0, 1, 0]),
        np.array([0.9, 0.8, 0.7, 0.1]),
    ) == pytest.approx(5 / 6)
    assert _average_precision(
        np.array([1, 0]),
        np.array([0.5, 0.5]),
    ) == 0.5
    assert _average_precision(
        np.array([0, 0]),
        np.array([0.1, 0.9]),
    ) is None


def test_threshold_analysis_handles_single_class_and_writes_reports(tmp_path):
    targets = np.zeros((3, 14), dtype=np.float32)
    probabilities = np.full((3, 14), 0.1, dtype=np.float32)
    targets[0, 0] = 1.0
    probabilities[0, 0] = 0.9
    probabilities[1, 0] = 0.8
    targets[:, 2] = 1.0
    analysis = _analyze_thresholds(targets, probabilities)

    assert analysis["validation_sample_count"] == 3
    assert list(analysis["per_class"]) == list(XRAY_LABELS)
    assert analysis["per_class"]["Atelectasis"]["selected"]["threshold"] == pytest.approx(
        0.9
    )
    no_positive = analysis["per_class"]["Cardiomegaly"]
    assert no_positive["selected"]["selection_status"] == (
        "not_selected_no_positive_validation_cases"
    )
    assert no_positive["selected"]["recall"] is None
    no_negative = analysis["per_class"]["Effusion"]
    assert no_negative["default_0_5"]["roc_auc"] is None
    assert no_negative["default_0_5"]["average_precision"] == 1.0
    assert no_negative["default_0_5"]["specificity"] is None

    output_dir = tmp_path / "outputs"
    (output_dir / "xray").mkdir(parents=True)
    json_path, csv_path = _save_threshold_reports(
        analysis, output_dir, "20261201T000000000000Z"
    )
    assert json_path.stat().st_size > 0
    assert csv_path.stat().st_size > 0
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["method"] == analysis["method"]
    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 14
    assert rows[0]["label"] == XRAY_LABELS[0]
    assert rows[0]["validation_sample_count"] == "3"
    assert float(rows[0]["selected_threshold"]) == pytest.approx(0.9)


def test_independent_calibration_limits_thresholds_and_reports_support(tmp_path):
    targets = np.zeros((40, 14), dtype=np.float32)
    probabilities = np.full((40, 14), 0.05, dtype=np.float32)
    targets[:10, 0] = 1.0
    probabilities[:10, 0] = 0.95
    probabilities[10:, 0] = 0.8
    targets[:2, 1] = 1.0
    targets[:, 3] = 1.0

    analysis = _analyze_calibration_thresholds(targets, probabilities)

    assert analysis["sample_count"] == 40
    assert analysis["threshold_bounds"] == [0.1, 0.9]
    assert analysis["per_class"]["Atelectasis"]["positive_cases"] == 10
    assert analysis["per_class"]["Atelectasis"]["negative_cases"] == 30
    assert analysis["selected_thresholds"]["Atelectasis"] == 0.9
    assert analysis["per_class"]["Cardiomegaly"]["selected"]["threshold"] == 0.5
    assert analysis["per_class"]["Cardiomegaly"]["selected"]["selection_status"] == (
        "default_due_to_low_calibration_support"
    )
    assert analysis["per_class"]["Effusion"]["selected"]["roc_auc"] is None
    assert analysis["per_class"]["Effusion"]["selected"]["average_precision"] is None
    assert analysis["per_class"]["Effusion"]["negative_cases"] == 40
    assert analysis["per_class"]["Infiltration"]["negative_cases"] == 0

    output_dir = tmp_path / "outputs"
    (output_dir / "xray").mkdir(parents=True)
    json_path, csv_path = _save_calibration_reports(
        analysis, output_dir, "20261201T000001Z"
    )
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["selected_thresholds"] == analysis["selected_thresholds"]
    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 14
    assert rows[0]["positive_cases"] == "10"
    assert rows[0]["negative_cases"] == "30"


def test_frozen_threshold_test_metrics_include_macro_and_micro_counts(tmp_path):
    targets = np.zeros((4, 14), dtype=np.float32)
    probabilities = np.full((4, 14), 0.1, dtype=np.float32)
    targets[:, 0] = [1.0, 0.0, 1.0, 0.0]
    probabilities[:, 0] = [0.8, 0.2, 0.4, 0.1]
    thresholds = {label: 0.5 for label in XRAY_LABELS}

    metrics = _evaluate_frozen_thresholds(targets, probabilities, thresholds)
    report = {
        "evaluation": metrics,
        "thresholds": thresholds,
    }

    assert metrics["sample_count"] == 4
    assert metrics["per_class"]["Atelectasis"]["tp"] == 1
    assert metrics["per_class"]["Atelectasis"]["fn"] == 1
    assert metrics["per_class"]["Cardiomegaly"]["roc_auc"] is None
    assert metrics["micro_average"]["positive_cases"] == 2
    assert "f1" in metrics["macro_average"]
    assert "average_precision" in metrics["micro_average"]

    output_dir = tmp_path / "outputs"
    (output_dir / "xray").mkdir(parents=True)
    json_path, csv_path = _save_test_reports(
        report, output_dir, "20261201T000002Z"
    )
    assert json_path.stat().st_size > 0
    assert csv_path.stat().st_size > 0
    with csv_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 14
    assert rows[0]["label"] == XRAY_LABELS[0]


def test_validation_reports_per_class_auc_and_undefined_metrics():
    from torch.utils.data import DataLoader, TensorDataset

    from app.ml.training import _evaluate

    class FixedLogitModel(torch.nn.Module):
        def forward(self, inputs):
            output = torch.full((len(inputs), 14), -2.0)
            output[0, 0] = 2.0
            return output

    targets = torch.zeros((2, 14), dtype=torch.float32)
    targets[0, 0] = 1.0
    data_loader = DataLoader(
        TensorDataset(torch.zeros((2, 1)), targets),
        batch_size=2,
        num_workers=0,
    )

    metrics = _evaluate(FixedLogitModel(), data_loader)

    assert list(metrics["per_class"]) == list(XRAY_LABELS)
    assert metrics["per_class"]["Atelectasis"]["auc"] == 1.0
    assert metrics["per_class"]["Cardiomegaly"]["auc"] is None
    assert metrics["per_class"]["Cardiomegaly"]["recall"] is None


def test_manifest_rejects_no_finding_combined_with_disease(tmp_path):
    dataset_root = tmp_path / "dataset"
    create_dataset(dataset_root)
    manifest_path = dataset_root / "labels.csv"
    with manifest_path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
        headers = list(rows[0].keys())
    rows[0]["Atelectasis"] = "1"
    rows[0][NO_FINDING_LABEL] = "1"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    try:
        load_manifest(dataset_root)
    except TrainingError as exc:
        assert "cannot be positive with a disease label" in str(exc)
    else:
        raise AssertionError("No Finding was accepted alongside a disease label.")
