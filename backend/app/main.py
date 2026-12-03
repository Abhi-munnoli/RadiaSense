from pathlib import Path
from datetime import datetime
from uuid import uuid4
import json
import shutil

from fastapi import FastAPI, Depends, UploadFile, File, Form, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, EmailStr
from sqlalchemy import func
from sqlalchemy.orm import Session

from .core.config import settings
from .core.security import get_current_user, hash_password, verify_password, create_access_token
from .database import (
    Base, engine, SessionLocal, get_db, User, Scan, ScanMetadata, AnalysisResult,
    Prediction, SegmentationResult, ExplainabilityResult, MedicalReport,
    ModelRegistry, ModelMetrics, DatasetRegistry, AuditLog,
)
from .services.image_service import validate_upload, preprocess_image
from .ml.inference import (
    CheckpointCompatibilityError,
    classify,
    find_checkpoint,
    make_demo_heatmap,
    make_xray_gradcam,
    make_mri_gradcam,
)
from .services.report_service import generate_pdf


Base.metadata.create_all(bind=engine)
app = FastAPI(title="RadiaSense", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


class RegisterIn(BaseModel):
    email: EmailStr
    name: str
    password: str
    role: str = "Radiologist"


class LoginIn(BaseModel):
    email: EmailStr
    password: str
    email: EmailStr
    password: str


class DatasetValidateIn(BaseModel):
    name: str
    path: str


class PredictionResponse(BaseModel):
    label: str
    probability: float | None
    threshold: float | None
    positive: bool


class AnalysisResponse(BaseModel):
    status: str
    detail: str
    predictions: list[PredictionResponse]
    demo_mode: bool
    model_name: str
    model_version: str


class AnalysisModelResponse(BaseModel):
    name: str | None
    version: str | None
    demoMode: bool


class AnalysisResultsResponse(BaseModel):
    status: str
    model: AnalysisModelResponse
    predictions: list[PredictionResponse]


class ExplainabilityResponse(BaseModel):
    status: str
    detail: str
    heatmapUrl: str


def audit(db: Session, user: User | None, action: str, resource: str, request: Request | None = None):
    db.add(AuditLog(
        user_id=user.id if user else None,
        action=action,
        resource=resource,
        ip_address=request.client.host if request and request.client else None,
    ))


@app.on_event("startup")
def seed_admin():
    db = SessionLocal()
    try:
        if db.query(User).count() == 0:
            db.add(User(email="admin@radiasense.example", name="RadiaSense Admin",
                        hashed_password=hash_password("Admin123!"), role="Admin"))
            db.commit()
        if db.query(ModelRegistry).count() == 0:
            db.add_all([
                ModelRegistry(name="Chest X-Ray classifier", version="demo", modality="xray", status="demo"),
                ModelRegistry(name="Brain MRI classifier", version="demo", modality="mri", status="demo"),
                ModelRegistry(name="U-Net segmentation", version="demo", modality="segmentation", status="demo"),
            ])
            db.commit()
    finally:
        db.close()


seed_admin()


@app.get("/health")
def health():
    return {"status": "ok", "demo_mode": settings.demo_mode}


@app.get("/api/system/status")
def system_status():
    return {"status": "online", "database": "connected", "demo_mode": settings.demo_mode,
            "trained_inference": "available only when a compatible checkpoint is registered"}


@app.post("/api/auth/register")
def register(payload: RegisterIn, request: Request, db: Session = Depends(get_db)):
    if db.query(User).filter(User.email == payload.email.lower()).first():
        raise HTTPException(409, "An account with this email already exists")
    if payload.role not in {"Admin", "Radiologist"}:
        raise HTTPException(400, "Role must be Admin or Radiologist")
    user = User(email=payload.email.lower(), name=payload.name,
                hashed_password=hash_password(payload.password), role=payload.role)
    db.add(user)
    db.commit()
    db.refresh(user)
    audit(db, user, "register", "user", request)
    db.commit()
    return {"id": user.id, "email": user.email, "name": user.name, "role": user.role}


@app.post("/api/auth/login")
def login(payload: LoginIn, request: Request, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == payload.email.lower()).first()
    if not user or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(401, "Invalid email or password")
    audit(db, user, "login", "auth", request)
    db.commit()
    return {"access_token": create_access_token(user.id), "token_type": "bearer",
            "user": {"id": user.id, "email": user.email, "name": user.name, "role": user.role}}


@app.post("/api/auth/logout")
def logout(db: Session = Depends(get_db), user: User = Depends(get_current_user), request: Request = None):
    audit(db, user, "logout", "auth", request)
    db.commit()
    return {"status": "logged_out"}


@app.get("/api/auth/me")
def me(user: User = Depends(get_current_user)):
    return {"id": user.id, "email": user.email, "name": user.name, "role": user.role}


@app.get("/api/dashboard/summary")
def dashboard(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    total = db.query(Scan).count()
    xray = db.query(Scan).filter(Scan.modality == "xray").count()
    mri = db.query(Scan).filter(Scan.modality == "mri").count()
    pending = db.query(Scan).filter(Scan.review_status == "Pending").count()
    completed = db.query(MedicalReport).count()
    return {
        "totalScans": total, "xrayScans": xray, "mriScans": mri,
        "pendingReviews": pending, "completedReports": completed,
        "demoMode": settings.demo_mode,
    }


@app.get("/api/dashboard/activity")
def activity(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    scans = db.query(Scan).order_by(Scan.uploaded_at.desc()).limit(10).all()
    return [{"scanId": s.scan_id, "modality": s.modality, "status": s.status,
             "reviewStatus": s.review_status, "uploadedAt": s.uploaded_at.isoformat()} for s in scans]


@app.post("/api/scans/upload")
async def upload_scan(
    file: UploadFile = File(...),
    modality: str = Form(...),
    patientRef: str = Form(...),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
    request: Request = None,
):
    modality = modality.lower()
    if modality not in {"xray", "mri"}:
        raise HTTPException(400, "Modality must be xray or mri")
    content = await file.read()
    try:
        kind, suffix = validate_upload(file.filename or "upload", content, settings.max_upload_bytes)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    scan_id = f"RS-{datetime.utcnow().strftime('%Y%m%d')}-{uuid4().hex[:8].upper()}"
    directory = Path(settings.upload_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{scan_id}{suffix}"
    path.write_bytes(content)
    try:
        image_info, metadata = preprocess_image(
            str(path),
            requested_modality=modality,
        ), None
        arr, metadata = image_info
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(422, f"Image preprocessing failed: {exc}") from exc

    scan = Scan(scan_id=scan_id, patient_ref=patientRef[:64], modality=modality,
                original_name=file.filename or "upload", stored_path=str(path),
                file_format=kind, status="Processed" if arr is not None else "Validation failed",
                owner_id=user.id)
    db.add(scan)
    db.flush()
    db.add(ScanMetadata(scan_id=scan.id, width=metadata["width"], height=metadata["height"],
                        dicom_metadata=json.dumps(metadata["dicom_metadata"]) if metadata["dicom_metadata"] else None,
                        normalized=metadata["normalized"]))
    audit(db, user, "upload", f"scan/{scan_id}", request)
    db.commit()
    db.refresh(scan)
    return {"scanId": scan.scan_id, "modality": scan.modality, "status": scan.status,
            "patientRef": scan.patient_ref, "metadata": metadata, "demoMode": settings.demo_mode}


@app.get("/api/scans")
def list_scans(modality: str | None = None, search: str | None = None, db: Session = Depends(get_db),
               _: User = Depends(get_current_user)):
    query = db.query(Scan)
    if modality:
        query = query.filter(Scan.modality == modality)
    if search:
        query = query.filter(Scan.scan_id.contains(search))
    scans = query.order_by(Scan.uploaded_at.desc()).all()
    return [{"scanId": s.scan_id, "modality": s.modality, "status": s.status,
             "reviewStatus": s.review_status, "uploadedAt": s.uploaded_at.isoformat(),
             "patientRef": s.patient_ref} for s in scans]


@app.get("/api/scans/{scan_id}")
def get_scan(scan_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(404, "Scan not found")
    meta = db.query(ScanMetadata).filter(ScanMetadata.scan_id == scan.id).first()
    return {"scanId": scan.scan_id, "modality": scan.modality, "status": scan.status,
            "reviewStatus": scan.review_status, "patientRef": scan.patient_ref,
            "uploadedAt": scan.uploaded_at.isoformat(), "storedPath": scan.stored_path,
            "metadata": {"width": meta.width if meta else None, "height": meta.height if meta else None,
                         "dicomMetadata": json.loads(meta.dicom_metadata) if meta and meta.dicom_metadata else None,
                         "normalized": meta.normalized if meta else False}}


@app.get("/api/scans/{scan_id}/image")
def scan_image(scan_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(404, "Scan not found")
    path = Path(scan.stored_path)
    if not path.is_file():
        raise HTTPException(404, "Stored scan image is unavailable")
    media_type = "application/dicom" if path.suffix.lower() == ".dcm" else (
        "image/jpeg" if path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    )
    return FileResponse(path, media_type=media_type)


@app.delete("/api/scans/{scan_id}")
def delete_scan(scan_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user), request: Request = None):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(404, "Scan not found")
    Path(scan.stored_path).unlink(missing_ok=True)
    audit(db, user, "delete", f"scan/{scan_id}", request)
    db.delete(scan)
    db.commit()
    return {"status": "deleted"}



def run_analysis(scan_id: str, modality: str, db: Session, user: User):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()

    if not scan:
        raise HTTPException(404, "Scan not found")

    if scan.modality != modality:
        raise HTTPException(
            409,
            f"Scan modality is {scan.modality}; expected {modality}"
        )

    arr, _ = preprocess_image(scan.stored_path)

    try:
        result = classify(arr, modality)
    except CheckpointCompatibilityError as exc:
        raise HTTPException(409, str(exc)) from exc

    try:
        # Remove previous predictions for this scan.
        db.query(Prediction).filter(
            Prediction.scan_id == scan.id
        ).delete(synchronize_session=False)

        # Insert the latest predictions.
        for item in result["predictions"]:
            db.add(
                Prediction(
                    scan_id=scan.id,
                    label=item["label"],
                    probability=item["probability"] or 0.0,
                    threshold=item["threshold"] or 0.0,
                    positive=item["positive"],
                )
            )

        # Reuse the existing analysis record if one exists.
        analysis = (
            db.query(AnalysisResult)
            .filter(AnalysisResult.scan_id == scan.id)
            .first()
        )

        if analysis is None:
            analysis = AnalysisResult(
                scan_id=scan.id,
                model_name=result["model_name"],
                model_version=result["model_version"],
                demo_mode=result["demo_mode"],
            )
            db.add(analysis)
        else:
            analysis.model_name = result["model_name"]
            analysis.model_version = result["model_version"]
            analysis.demo_mode = result["demo_mode"]

        scan.status = "Analysis complete"

        db.commit()

    except Exception:
        db.rollback()
        raise

    return result


@app.post("/api/analysis/xray/{scan_id}", response_model=AnalysisResponse)
def xray_analysis(scan_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return run_analysis(scan_id, "xray", db, user)


@app.post("/api/analysis/mri/{scan_id}", response_model=AnalysisResponse)
def mri_analysis(scan_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    return run_analysis(scan_id, "mri", db, user)


@app.get("/api/analysis/{scan_id}/results", response_model=AnalysisResultsResponse)
def analysis_results(scan_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(404, "Scan not found")
    predictions = db.query(Prediction).filter(Prediction.scan_id == scan.id).all()
    analysis = db.query(AnalysisResult).filter(AnalysisResult.scan_id == scan.id).order_by(AnalysisResult.created_at.desc()).first()
    return {"status": scan.status,
            "model": {"name": analysis.model_name if analysis else None,
                      "version": analysis.model_version if analysis else None,
                      "demoMode": analysis.demo_mode if analysis else True},
            "predictions": [{"label": p.label, "probability": p.probability if not (analysis and analysis.demo_mode) else None,
                             "threshold": p.threshold if not (analysis and analysis.demo_mode) else None,
                             "positive": p.positive} for p in predictions]}


@app.post("/api/segmentation/{scan_id}")
def segmentation(scan_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(404, "Scan not found")
    result = SegmentationResult(scan_id=scan.id, model_name="U-Net",
                                status="Unavailable", details="No trained segmentation checkpoint is loaded.")
    db.add(result)
    db.commit()
    return {"status": result.status, "detail": result.details}


@app.get("/api/segmentation/{scan_id}/results")
def segmentation_results(scan_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(404, "Scan not found")
    result = db.query(SegmentationResult).filter(SegmentationResult.scan_id == scan.id).order_by(SegmentationResult.id.desc()).first()
    return {"status": result.status if result else "Unavailable",
            "detail": result.details if result else "Segmentation has not been run."}


@app.post("/api/explainability/{scan_id}", response_model=ExplainabilityResponse)
def explainability(scan_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(404, "Scan not found")
    arr, _ = preprocess_image(scan.stored_path)
    if scan.modality == "xray":
        try:
            checkpoint = find_checkpoint("xray")
            if checkpoint is None:
                heatmap, overlay = make_demo_heatmap(arr, scan.scan_id)
                status = "Demo placeholder"
                detail = "Grad-CAM activation is unavailable without an active X-ray checkpoint."
            else:
                heatmap, overlay, target_label = make_xray_gradcam(arr, scan.scan_id)
                status = "Generated"
                detail = (
                    f"14-label DenseNet121 Grad-CAM for {target_label}. "
                    "Research visualization only; not a clinical explanation."
                )
        except CheckpointCompatibilityError as exc:
            raise HTTPException(409, str(exc)) from exc
    elif scan.modality == "mri":
        try:
            checkpoint = find_checkpoint("mri")
            if checkpoint is None:
                heatmap, overlay = make_demo_heatmap(arr, scan.scan_id)
                status = "Demo placeholder"
                detail = "Grad-CAM activation is unavailable without an active MRI checkpoint."
            else:
                heatmap, overlay, target_label = make_mri_gradcam(arr, scan.scan_id)
                status = "Generated"
                detail = (
                    f"4-label ResNet18 MRI Grad-CAM for {target_label}. "
                    "Research visualization only; not a clinical explanation."
                )
        except CheckpointCompatibilityError as exc:
            raise HTTPException(409, str(exc)) from exc
    else:
        raise HTTPException(409, f"Explainability is not supported for modality {scan.modality}")

    result = (
        db.query(ExplainabilityResult)
        .filter(ExplainabilityResult.scan_id == scan.id)
        .order_by(ExplainabilityResult.id.desc())
        .first()
    )
    if result is None:
        result = ExplainabilityResult(scan_id=scan.id, method="Grad-CAM",
                                      heatmap_path=heatmap, overlay_path=overlay,
                                      status=status)
        db.add(result)
    else:
        result.method = "Grad-CAM"
        result.heatmap_path = heatmap
        result.overlay_path = overlay
        result.status = status
    try:
        db.commit()
    except Exception:
        db.rollback()
        raise
    return {"status": status, "detail": detail,
            "heatmapUrl": f"/api/explainability/{scan_id}/heatmap"}


@app.get("/api/explainability/{scan_id}/heatmap")
def heatmap(scan_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(404, "Scan not found")
    result = db.query(ExplainabilityResult).filter(ExplainabilityResult.scan_id == scan.id).order_by(ExplainabilityResult.id.desc()).first()
    if not result:
        raise HTTPException(404, "Heatmap has not been generated")
    return FileResponse(result.overlay_path, media_type="image/png")


@app.post("/api/reports/{scan_id}/generate")
def generate_report(scan_id: str, db: Session = Depends(get_db), user: User = Depends(get_current_user), request: Request = None):
    scan = db.query(Scan).filter(Scan.scan_id == scan_id).first()
    if not scan:
        raise HTTPException(404, "Scan not found")
    analysis = db.query(AnalysisResult).filter(AnalysisResult.scan_id == scan.id).order_by(AnalysisResult.created_at.desc()).first()
    if not analysis:
        raise HTTPException(409, "Run analysis before generating a report")
    predictions = db.query(Prediction).filter(Prediction.scan_id == scan.id).all()
    report_id = f"RPT-{uuid4().hex[:10].upper()}"
    pdf_path = str(Path(settings.report_dir) / f"{report_id}.pdf")
    analysis_dict = {"model_name": analysis.model_name, "model_version": analysis.model_version, "status": "Complete"}
    prediction_dicts = [{"label": p.label, "probability": None if analysis.demo_mode else p.probability} for p in predictions]
    generate_pdf(report_id, pdf_path, scan, analysis_dict, prediction_dicts)
    report = MedicalReport(report_id=report_id, scan_id=scan.id, pdf_path=pdf_path)
    db.add(report)
    audit(db, user, "generate_report", f"report/{report_id}", request)
    db.commit()
    db.refresh(report)
    return {"reportId": report.report_id, "scanId": scan.scan_id, "downloadUrl": f"/api/reports/{report.report_id}/download"}


@app.get("/api/reports")
def reports(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    rows = db.query(MedicalReport).order_by(MedicalReport.created_at.desc()).all()
    return [{"reportId": r.report_id, "scanId": r.scan.scan_id,
             "createdAt": r.created_at.isoformat()} for r in rows]


@app.get("/api/reports/{report_id}")
def report_detail(report_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    report = db.query(MedicalReport).filter(MedicalReport.report_id == report_id).first()
    if not report:
        raise HTTPException(404, "Report not found")
    return {"reportId": report.report_id, "scanId": report.scan.scan_id, "createdAt": report.created_at.isoformat()}


@app.get("/api/reports/{report_id}/download")
def report_download(report_id: str, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    report = db.query(MedicalReport).filter(MedicalReport.report_id == report_id).first()
    if not report:
        raise HTTPException(404, "Report not found")
    if not Path(report.pdf_path).exists():
        raise HTTPException(404, "PDF file is unavailable")
    return FileResponse(report.pdf_path, media_type="application/pdf", filename=f"{report_id}.pdf")


@app.get("/api/models")
def models(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return [{"id": m.id, "name": m.name, "version": m.version, "modality": m.modality,
             "status": m.status, "checkpointPath": m.checkpoint_path} for m in db.query(ModelRegistry).all()]


@app.post("/api/models/train")
def train_model(payload: dict, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    modality = payload.get("modality")
    dataset_path = payload.get("datasetPath")
    if modality not in {"xray", "mri", "segmentation"}:
        raise HTTPException(400, "Invalid modality")
    if not dataset_path or not Path(dataset_path).exists():
        raise HTTPException(400, "Dataset path does not exist")
    model = db.query(ModelRegistry).filter(ModelRegistry.modality == modality).first()
    if not model:
        model = ModelRegistry(name=f"{modality} model", version="pending", modality=modality, status="blocked")
        db.add(model)
        db.flush()
    model.status = "Blocked: dataset validation and training implementation required"
    db.commit()
    return {"status": model.status, "modelId": model.id,
            "detail": "No automatic training or synthetic metrics are permitted."}


@app.get("/api/models/metrics")
def model_metrics(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    rows = db.query(ModelMetrics).order_by(ModelMetrics.evaluated_at.desc()).all()
    return [{"modelId": r.model_id, "metrics": json.loads(r.metrics_json),
             "evaluatedAt": r.evaluated_at.isoformat()} for r in rows]


@app.get("/api/models/{model_id}/status")
def model_status(model_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    model = db.get(ModelRegistry, model_id)
    if not model:
        raise HTTPException(404, "Model not found")
    return {"id": model.id, "name": model.name, "version": model.version,
            "status": model.status, "checkpointPath": model.checkpoint_path}


@app.get("/api/datasets")
def datasets(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return [{"id": d.id, "name": d.name, "path": d.path, "status": d.status, "details": d.details}
            for d in db.query(DatasetRegistry).all()]


@app.post("/api/datasets/validate")
def validate_dataset(payload: DatasetValidateIn, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    path = Path(payload.path)
    status = "available" if path.exists() and any(path.rglob("*")) else ("missing" if not path.exists() else "empty")
    details = "Directory exists and contains files." if status == "available" else "Directory missing or empty."
    row = DatasetRegistry(name=payload.name, path=str(path), status=status, details=details)
    db.add(row)
    db.commit()
    return {"id": row.id, "name": row.name, "path": row.path, "status": row.status, "details": row.details}
