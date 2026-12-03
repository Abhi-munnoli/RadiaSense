import hashlib
import json
import numpy as np
import pytest
import torch

from app.ml import inference
from app.ml.training import build_model
from app.ml.xray_model import XRAY_LABELS, preprocess_xray_array
from app.ml.mri_model import MRI_LABELS, build_mri_model, preprocess_mri_array


def write_checkpoint(path, model, labels=XRAY_LABELS, num_classes=14, thresholds=None):
    torch.save(
        {
            "model_name": "DenseNet121",
            "modality": "xray",
            "format_version": 2,
            "labels": list(labels),
            "num_classes": num_classes,
            "no_finding_is_model_output": False,
            "thresholds": thresholds or {label: 0.5 for label in XRAY_LABELS},
            "model_state_dict": model.state_dict(),
        },
        path,
    )


def activate_checkpoint(model_dir, checkpoint_path):
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    (model_dir / "xray" / "active.json").write_text(
        json.dumps({"checkpoint": checkpoint_path.name, "sha256": digest}),
        encoding="utf-8",
    )


def test_demo_xray_response_lists_all_disease_labels(monkeypatch):
    monkeypatch.setattr(inference, "find_checkpoint", lambda _: None)

    result = inference.classify(np.zeros((32, 32, 3), dtype=np.float32), "xray")

    assert [prediction["label"] for prediction in result["predictions"]] == list(XRAY_LABELS)
    assert all(prediction["probability"] is None for prediction in result["predictions"])


def test_mri_demo_labels_remain_unchanged(monkeypatch):
    monkeypatch.setattr(inference, "find_checkpoint", lambda _: None)

    result = inference.classify(np.zeros((32, 32, 3), dtype=np.float32), "mri")

    assert [prediction["label"] for prediction in result["predictions"]] == [
        "Glioma", "Meningioma", "Pituitary tumor", "No tumor",
    ]


def test_ten_label_checkpoint_is_rejected_explicitly(tmp_path):
    checkpoint_path = tmp_path / "legacy-xray.pth"
    torch.save(
        {
            "model_name": "DenseNet121",
            "modality": "xray",
            "format_version": 1,
            "labels": list(XRAY_LABELS[:10]),
            "num_classes": 10,
        },
        checkpoint_path,
    )

    with pytest.raises(inference.CheckpointCompatibilityError, match="declares 10 labels"):
        inference.load_xray_checkpoint(checkpoint_path)


def test_valid_checkpoint_maps_fourteen_cpu_predictions(monkeypatch, tmp_path):
    model_dir = tmp_path / "models"
    xray_dir = model_dir / "xray"
    xray_dir.mkdir(parents=True)
    checkpoint_path = xray_dir / "densenet121-14.pth"
    model = build_model()
    write_checkpoint(checkpoint_path, model)
    del model
    activate_checkpoint(model_dir, checkpoint_path)
    monkeypatch.setattr(inference.settings, "model_dir", str(model_dir))

    result = inference.classify(np.zeros((32, 32, 3), dtype=np.float32), "xray")

    assert [prediction["label"] for prediction in result["predictions"]] == list(XRAY_LABELS)
    assert len(result["predictions"]) == 14
    assert all(
        isinstance(prediction["probability"], float)
        and np.isfinite(prediction["probability"])
        and 0.0 <= prediction["probability"] <= 1.0
        and prediction["positive"]
        == (prediction["probability"] >= prediction["threshold"])
        for prediction in result["predictions"]
    )
    assert result["demo_mode"] is False


def test_xray_checkpoint_without_active_manifest_is_not_selected(monkeypatch, tmp_path):
    model_dir = tmp_path / "models"
    xray_dir = model_dir / "xray"
    xray_dir.mkdir(parents=True)
    (xray_dir / "arbitrary-newest.pth").write_bytes(b"not a checkpoint")
    monkeypatch.setattr(inference.settings, "model_dir", str(model_dir))

    assert inference.find_checkpoint("xray") is None
    result = inference.classify(np.zeros((16, 16, 3), dtype=np.float32), "xray")
    assert result["demo_mode"] is True
    assert all(item["probability"] is None for item in result["predictions"])


def test_active_manifest_hash_mismatch_fails_explicitly(monkeypatch, tmp_path):
    model_dir = tmp_path / "models"
    xray_dir = model_dir / "xray"
    xray_dir.mkdir(parents=True)
    (xray_dir / "model.pth").write_bytes(b"checkpoint")
    (xray_dir / "active.json").write_text(
        json.dumps({"checkpoint": "model.pth", "sha256": "0" * 64}),
        encoding="utf-8",
    )
    monkeypatch.setattr(inference.settings, "model_dir", str(model_dir))

    with pytest.raises(inference.CheckpointCompatibilityError, match="SHA-256"):
        inference.find_checkpoint("xray")


def test_mri_checkpoint_selection_requires_active_manifest(monkeypatch, tmp_path):
    model_dir = tmp_path / "models"
    mri_dir = model_dir / "mri"
    mri_dir.mkdir(parents=True)
    older = mri_dir / "older.pt"
    newer = mri_dir / "newer.pt"
    older.write_bytes(b"older")
    newer.write_bytes(b"newer")
    import os

    os.utime(older, (100, 100))
    os.utime(newer, (200, 200))
    monkeypatch.setattr(inference.settings, "model_dir", str(model_dir))

    assert inference.find_checkpoint("mri") is None


def test_nonfinite_xray_logits_are_rejected(monkeypatch, tmp_path):
    class NonFiniteModel(torch.nn.Module):
        def forward(self, image):
            return torch.full((len(image), 14), float("nan"))

    checkpoint_path = tmp_path / "model.pth"
    checkpoint_path.write_bytes(b"active")
    monkeypatch.setattr(inference, "find_checkpoint", lambda _: checkpoint_path)
    monkeypatch.setattr(
        inference,
        "load_xray_checkpoint",
        lambda _: (NonFiniteModel(), {label: 0.5 for label in XRAY_LABELS}),
    )

    with pytest.raises(inference.CheckpointCompatibilityError, match="non-finite"):
        inference.classify(np.zeros((16, 16, 3), dtype=np.float32), "xray")


def test_checkpoint_loads_label_specific_thresholds(tmp_path):
    checkpoint_path = tmp_path / "densenet121-calibrated.pth"
    model = build_model()
    thresholds = {label: 0.5 for label in XRAY_LABELS}
    thresholds["Atelectasis"] = 0.23
    write_checkpoint(checkpoint_path, model, thresholds=thresholds)

    _, loaded_thresholds = inference.load_xray_checkpoint(checkpoint_path)

    assert list(loaded_thresholds) == list(XRAY_LABELS)
    assert loaded_thresholds["Atelectasis"] == 0.23
    assert all(
        loaded_thresholds[label] == 0.5 for label in XRAY_LABELS[1:]
    )


def test_gradcam_can_target_fourteenth_output():
    model = build_model()
    image = preprocess_xray_array(np.zeros((224, 224, 3), dtype=np.float32)).unsqueeze(0)

    heatmap, label = inference.compute_xray_gradcam(model, image, target_label="Hernia")

    assert label == "Hernia"
    assert heatmap.shape == (224, 224)
    assert np.isfinite(heatmap).all()


def test_mri_resnet18_shape_and_preprocessing():
    model = build_mri_model()
    tensor = preprocess_mri_array(np.zeros((32, 32, 3), dtype=np.uint8)).unsqueeze(0)
    assert tensor.shape == (1, 3, 224, 224)
    with torch.inference_mode():
        logits = model(tensor)
    assert logits.shape == (1, 4)
    assert next(model.parameters()).device.type == "cpu"


def test_valid_mri_checkpoint_hash_and_inference(monkeypatch, tmp_path):
    model_dir = tmp_path / "models"
    mri_dir = model_dir / "mri"
    mri_dir.mkdir(parents=True)
    checkpoint_path = mri_dir / "resnet18-mri.pth"
    model = build_mri_model()
    torch.save({
        "format_version": 2,
        "model_name": "ResNet18",
        "architecture": "resnet18",
        "modality": "mri",
        "labels": list(MRI_LABELS),
        "num_classes": 4,
        "preprocessing": {
            "image_size": [224, 224],
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "color_mode": "RGB",
        },
        "model_state_dict": model.state_dict(),
    }, checkpoint_path)
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    (mri_dir / "active.json").write_text(
        json.dumps({"checkpoint": checkpoint_path.name, "sha256": digest}),
        encoding="utf-8",
    )
    monkeypatch.setattr(inference.settings, "model_dir", str(model_dir))

    result = inference.classify(np.zeros((32, 32, 3), dtype=np.uint8), "mri")

    assert result["demo_mode"] is False
    assert len(result["predictions"]) == 4
    assert [item["label"] for item in result["predictions"]] == list(MRI_LABELS)
    assert all(0.0 <= item["probability"] <= 1.0 for item in result["predictions"])


def test_mri_hash_mismatch_and_invalid_metadata(monkeypatch, tmp_path):
    model_dir = tmp_path / "models"
    mri_dir = model_dir / "mri"
    mri_dir.mkdir(parents=True)
    checkpoint_path = mri_dir / "bad.pth"
    checkpoint_path.write_bytes(b"bad")
    (mri_dir / "active.json").write_text(
        json.dumps({"checkpoint": "bad.pth", "sha256": "0" * 64}),
        encoding="utf-8",
    )
    monkeypatch.setattr(inference.settings, "model_dir", str(model_dir))
    with pytest.raises(inference.CheckpointCompatibilityError, match="SHA-256"):
        inference.find_checkpoint("mri")
