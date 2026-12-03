from io import BytesIO
import hashlib
import json
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from fastapi.testclient import TestClient
from PIL import Image
import torch
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from app.core.security import get_current_user
from app.database import Base, ExplainabilityResult, Scan, User, get_db
from app.main import app
from app.ml.inference import XRAY_LABELS


client = TestClient(app)


@pytest.fixture
def explainability_database(tmp_path):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'explainability-tests.db'}",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    test_session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    db = test_session_factory()
    user = User(
        email="explainability-test@example.com",
        name="Explainability Test",
        hashed_password="unused",
        role="Radiologist",
    )
    db.add(user)
    db.flush()
    scan_ids = {}
    for modality in ("xray", "mri"):
        image_path = tmp_path / f"{modality}.png"
        Image.new("RGB", (32, 32), (100, 100, 100)).save(image_path)
        scan = Scan(
            scan_id=f"TEST-{modality.upper()}",
            patient_ref="TEST-EXPLAINABILITY",
            modality=modality,
            original_name=image_path.name,
            stored_path=str(image_path),
            file_format="png",
            owner_id=user.id,
        )
        db.add(scan)
        scan_ids[modality] = scan.scan_id
    db.commit()
    db.close()

    original_overrides = app.dependency_overrides.copy()

    def override_get_db():
        with test_session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = lambda: user
    try:
        yield test_session_factory, scan_ids
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)
        engine.dispose()


def make_dicom(path, modality):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    ds.Modality = modality
    ds.Rows = 2
    ds.Columns = 2
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = np.array([[0, 100], [200, 300]], dtype="<u2").tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path.read_bytes()


def login():
    response = client.post("/api/auth/login", json={
        "email": "admin@radiasense.example",
        "password": "Admin123!",
    })
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_login_and_dashboard():
    headers = login()
    assert client.get("/api/auth/me", headers=headers).status_code == 200
    response = client.get("/api/dashboard/summary", headers=headers)
    assert response.status_code == 200
    assert "totalScans" in response.json()


def test_png_upload_and_analysis_workflow(tmp_path, monkeypatch):
    headers = login()
    image = Image.new("RGB", (32, 32), (120, 120, 120))
    data = BytesIO()
    image.save(data, format="PNG")
    response = client.post(
        "/api/scans/upload",
        headers=headers,
        data={"modality": "xray", "patientRef": "TEST-PSEUDONYM"},
        files={"file": ("test.png", data.getvalue(), "image/png")},
    )
    assert response.status_code == 200
    scan_id = response.json()["scanId"]
    # Isolate this test from real trained checkpoints.
    monkeypatch.setattr(
        "app.ml.inference.settings.model_dir",
        str(tmp_path)
    )
    repeated_analysis = client.post(
        f"/api/analysis/xray/{scan_id}",
        headers=headers,
    )
    assert repeated_analysis.status_code == 200
    assert repeated_analysis.json()["demo_mode"] is True
    assert len(repeated_analysis.json()["predictions"]) == 14
    report = client.post(f"/api/reports/{scan_id}/generate", headers=headers)
    assert report.status_code == 200
    report_id = report.json()["reportId"]
    download = client.get(f"/api/reports/{report_id}/download", headers=headers)
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/pdf"


def test_invalid_extension():
    headers = login()
    response = client.post(
        "/api/scans/upload",
        headers=headers,
        data={"modality": "mri", "patientRef": "TEST-PSEUDONYM"},
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_dicom_modality_matches_requested_xray_and_mri(tmp_path):
    headers = login()
    for dicom_modality, requested_modality in (("CR", "xray"), ("MR", "mri")):
        content = make_dicom(tmp_path / f"{dicom_modality}.dcm", dicom_modality)
        accepted = client.post(
            "/api/scans/upload",
            headers=headers,
            data={"modality": requested_modality, "patientRef": "TEST-DICOM"},
            files={"file": (f"{dicom_modality}.dcm", content, "application/dicom")},
        )
        assert accepted.status_code == 200
        analysis = client.post(
            f"/api/analysis/{requested_modality}/{accepted.json()['scanId']}",
            headers=headers,
        )
        assert analysis.status_code == 200
        if requested_modality == "mri":
            assert [item["label"] for item in analysis.json()["predictions"]] == [
                "Glioma", "Meningioma", "Pituitary tumor", "No tumor",
            ]

    for dicom_modality, requested_modality in (("MR", "xray"), ("CR", "mri")):
        content = make_dicom(tmp_path / f"mismatch-{dicom_modality}.dcm", dicom_modality)
        rejected = client.post(
            "/api/scans/upload",
            headers=headers,
            data={"modality": requested_modality, "patientRef": "TEST-DICOM"},
            files={"file": (f"{dicom_modality}.dcm", content, "application/dicom")},
        )
        assert rejected.status_code == 422
        assert "incompatible with requested" in rejected.json()["detail"]


def test_non_dicom_image_is_not_rejected_for_lack_of_modality_metadata():
    headers = login()
    image = Image.new("RGB", (16, 16), (90, 90, 90))
    data = BytesIO()
    image.save(data, format="PNG")

    response = client.post(
        "/api/scans/upload",
        headers=headers,
        data={"modality": "mri", "patientRef": "TEST-MRI-PNG"},
        files={"file": ("mri.png", data.getvalue(), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["modality"] == "mri"


def test_repeated_mri_analysis_updates_existing_records_without_error(tmp_path, monkeypatch):
    headers = login()
    image = Image.new("RGB", (32, 32), (90, 90, 90))
    data = BytesIO()
    image.save(data, format="PNG")
    upload = client.post(
        "/api/scans/upload",
        headers=headers,
        data={"modality": "mri", "patientRef": "TEST-MRI-REPEAT"},
        files={"file": ("repeat-mri.png", data.getvalue(), "image/png")},
    )
    assert upload.status_code == 200
    monkeypatch.setattr("app.ml.inference.settings.model_dir", str(tmp_path))

    first = client.post(f"/api/analysis/mri/{upload.json()['scanId']}", headers=headers)
    second = client.post(f"/api/analysis/mri/{upload.json()['scanId']}", headers=headers)

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["demo_mode"] is True
    assert len(second.json()["predictions"]) == 4


def test_legacy_xray_checkpoint_returns_conflict(tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    checkpoint_dir = model_dir / "xray"
    checkpoint_dir.mkdir(parents=True)
    checkpoint_path = checkpoint_dir / "legacy.pth"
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
    (checkpoint_dir / "active.json").write_text(
        json.dumps(
            {
                "checkpoint": checkpoint_path.name,
                "sha256": hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("app.ml.inference.settings.model_dir", str(model_dir))
    headers = login()
    image = Image.new("RGB", (32, 32), (120, 120, 120))
    data = BytesIO()
    image.save(data, format="PNG")
    upload = client.post(
        "/api/scans/upload",
        headers=headers,
        data={"modality": "xray", "patientRef": "TEST-LEGACY-CHECKPOINT"},
        files={"file": ("legacy-checkpoint.png", data.getvalue(), "image/png")},
    )
    assert upload.status_code == 200

    analysis = client.post(
        f"/api/analysis/xray/{upload.json()['scanId']}",
        headers=headers,
    )

    assert analysis.status_code == 409
    assert "declares 10 labels" in analysis.json()["detail"]


@pytest.mark.parametrize(
    ("modality", "target_label"),
    (("xray", "Pneumonia"), ("mri", "Glioma")),
)
def test_explainability_generates_and_reuses_result(
    tmp_path, monkeypatch, explainability_database, modality, target_label
):
    test_session_factory, scan_ids = explainability_database
    checkpoint_lookups = []
    gradcam_calls = []
    generated_paths = []

    def find_checkpoint(requested_modality):
        checkpoint_lookups.append(requested_modality)
        return tmp_path / f"{requested_modality}.pth"

    def make_gradcam(requested_modality):
        def generate(_image, scan_id):
            gradcam_calls.append((requested_modality, scan_id))
            generation = len(gradcam_calls)
            heatmap_path = tmp_path / f"{scan_id}-{generation}-heatmap.png"
            overlay_path = tmp_path / f"{scan_id}-{generation}-overlay.png"
            Image.new("RGB", (8, 8), (generation, 0, 0)).save(heatmap_path)
            Image.new("RGB", (8, 8), (0, generation, 0)).save(overlay_path)
            generated_paths.append((heatmap_path, overlay_path))
            return str(heatmap_path), str(overlay_path), target_label

        return generate

    monkeypatch.setattr("app.main.find_checkpoint", find_checkpoint)
    monkeypatch.setattr("app.main.make_xray_gradcam", make_gradcam("xray"))
    monkeypatch.setattr("app.main.make_mri_gradcam", make_gradcam("mri"))
    headers = {"Authorization": "Bearer not-used-by-dependency-override"}
    endpoint = f"/api/explainability/{scan_ids[modality]}"

    first = client.post(endpoint, headers=headers)
    second = client.post(endpoint, headers=headers)

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["status"] == "Generated"
    assert target_label in second.json()["detail"]
    assert second.json()["heatmapUrl"] == endpoint + "/heatmap"
    assert checkpoint_lookups == [modality, modality]
    assert gradcam_calls == [(modality, scan_ids[modality])] * 2

    with test_session_factory() as db:
        internal_scan_id = (
            db.query(Scan.id).filter(Scan.scan_id == scan_ids[modality]).scalar()
        )
        results = (
            db.query(ExplainabilityResult)
            .filter(ExplainabilityResult.scan_id == internal_scan_id)
            .all()
        )
        assert len(results) == 1
        assert results[0].method == "Grad-CAM"
        assert results[0].status == "Generated"
        assert results[0].heatmap_path == str(generated_paths[-1][0])
        assert results[0].overlay_path == str(generated_paths[-1][1])

    heatmap = client.get(second.json()["heatmapUrl"], headers=headers)
    assert heatmap.status_code == 200
    assert heatmap.headers["content-type"] == "image/png"
