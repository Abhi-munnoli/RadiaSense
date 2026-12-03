from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.ml.mri_model import MRI_LABELS, build_mri_model, preprocess_mri_array
from app.ml.mri_training import (
    MriTrainingError,
    MRIDataset,
    load_mri_manifest,
    map_mri_class_name,
)


def test_mri_class_mapping_is_explicit():
    assert map_mri_class_name("glioma") == "Glioma"
    assert map_mri_class_name("meningioma") == "Meningioma"
    assert map_mri_class_name("pituitary") == "Pituitary tumor"
    assert map_mri_class_name("notumor") == "No tumor"
    with pytest.raises(MriTrainingError, match="Unknown MRI class"):
        map_mri_class_name("unknown")


def test_mri_directory_manifest_and_dataset(tmp_path):
    for split in ("Training", "Testing"):
        for class_name in ("glioma", "meningioma", "pituitary", "notumor"):
            directory = tmp_path / split / class_name
            directory.mkdir(parents=True)
            Image.new("RGB", (16, 16), 128).save(directory / "scan.png")

    splits = load_mri_manifest(tmp_path)

    assert len(splits["train"]) == 4
    assert len(splits["val"]) == 4
    tensor, label = MRIDataset(splits["train"])[0]
    assert tensor.shape == (3, 224, 224)
    assert label.shape == ()
    assert list(MRI_LABELS) == ["Glioma", "Meningioma", "Pituitary tumor", "No tumor"]


def test_mri_manifest_rejects_empty_dataset(tmp_path):
    with pytest.raises(MriTrainingError, match="No MRI images"):
        load_mri_manifest(tmp_path)


def test_mri_model_output_and_preprocessing():
    model = build_mri_model()
    tensor = preprocess_mri_array(np.zeros((20, 20, 3), dtype=np.uint8)).unsqueeze(0)
    assert tensor.shape == (1, 3, 224, 224)
