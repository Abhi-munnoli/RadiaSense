from datetime import datetime
from sqlalchemy import create_engine, ForeignKey, DateTime, Float, Integer, String, Text, Boolean, Index
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .core.config import settings


engine = create_engine(settings.database_url, connect_args={"check_same_thread": False} if settings.database_url.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String, unique=True, index=True)
    name: Mapped[str] = mapped_column(String)
    hashed_password: Mapped[str] = mapped_column(String)
    role: Mapped[str] = mapped_column(String, default="Radiologist")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Scan(Base):
    __tablename__ = "scans"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_id: Mapped[str] = mapped_column(String, unique=True, index=True)
    patient_ref: Mapped[str] = mapped_column(String)
    modality: Mapped[str] = mapped_column(String, index=True)
    original_name: Mapped[str] = mapped_column(String)
    stored_path: Mapped[str] = mapped_column(String)
    file_format: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String, default="Uploaded")
    review_status: Mapped[str] = mapped_column(String, default="Pending")
    uploaded_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    owner: Mapped["User"] = relationship()
    metadata_rows: Mapped[list["ScanMetadata"]] = relationship(back_populates="scan", cascade="all, delete-orphan")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="scan", cascade="all, delete-orphan")
    seg_results: Mapped[list["SegmentationResult"]] = relationship(back_populates="scan", cascade="all, delete-orphan")
    explain_results: Mapped[list["ExplainabilityResult"]] = relationship(back_populates="scan", cascade="all, delete-orphan")
    reports: Mapped[list["MedicalReport"]] = relationship(back_populates="scan", cascade="all, delete-orphan")


Index("ix_scans_modality_uploaded", Scan.modality, Scan.uploaded_at)


class ScanMetadata(Base):
    __tablename__ = "scan_metadata"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id"), index=True)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    dicom_metadata: Mapped[str | None] = mapped_column(Text)
    normalized: Mapped[bool] = mapped_column(Boolean, default=False)
    scan: Mapped["Scan"] = relationship(back_populates="metadata_rows")


class AnalysisResult(Base):
    __tablename__ = "analysis_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id"), unique=True)
    model_name: Mapped[str] = mapped_column(String)
    model_version: Mapped[str] = mapped_column(String)
    demo_mode: Mapped[bool] = mapped_column(Boolean)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id"), index=True)
    label: Mapped[str] = mapped_column(String)
    probability: Mapped[float] = mapped_column(Float)
    threshold: Mapped[float] = mapped_column(Float)
    positive: Mapped[bool] = mapped_column(Boolean)
    scan: Mapped["Scan"] = relationship(back_populates="predictions")


class SegmentationResult(Base):
    __tablename__ = "segmentation_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id"), index=True)
    mask_path: Mapped[str | None] = mapped_column(String)
    overlay_path: Mapped[str | None] = mapped_column(String)
    model_name: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    details: Mapped[str | None] = mapped_column(Text)
    scan: Mapped["Scan"] = relationship(back_populates="seg_results")


class ExplainabilityResult(Base):
    __tablename__ = "explainability_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id"), index=True)
    method: Mapped[str] = mapped_column(String)
    heatmap_path: Mapped[str | None] = mapped_column(String)
    overlay_path: Mapped[str | None] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    scan: Mapped["Scan"] = relationship(back_populates="explain_results")


class MedicalReport(Base):
    __tablename__ = "medical_reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    report_id: Mapped[str] = mapped_column(String, unique=True, index=True)
    scan_id: Mapped[int] = mapped_column(ForeignKey("scans.id"), index=True)
    pdf_path: Mapped[str] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    scan: Mapped["Scan"] = relationship(back_populates="reports")


class ModelRegistry(Base):
    __tablename__ = "model_registry"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    version: Mapped[str] = mapped_column(String)
    modality: Mapped[str] = mapped_column(String)
    checkpoint_path: Mapped[str | None] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class ModelMetrics(Base):
    __tablename__ = "model_metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("model_registry.id"))
    metrics_json: Mapped[str] = mapped_column(Text)
    evaluated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class DatasetRegistry(Base):
    __tablename__ = "dataset_registry"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    path: Mapped[str] = mapped_column(String)
    status: Mapped[str] = mapped_column(String)
    details: Mapped[str | None] = mapped_column(Text)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    action: Mapped[str] = mapped_column(String)
    resource: Mapped[str] = mapped_column(String)
    timestamp: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    ip_address: Mapped[str | None] = mapped_column(String)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
