from pathlib import Path
import io

import numpy as np
from PIL import Image, ImageOps
import pydicom
from pydicom.pixels import apply_modality_lut, apply_voi_lut


ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".dcm"}
MAX_DICOM_DECODED_PIXELS = 40_000_000
MAX_DICOM_DIMENSION = 16_384
_XRAY_MODALITIES = {"CR", "DX", "DR", "XR"}
_MRI_MODALITIES = {"MR"}
_KNOWN_MODALITIES = {
    "CR", "CT", "DX", "ECG", "EEG", "ES", "IO", "MG", "MR", "NM",
    "OT", "PR", "PT", "PX", "RF", "RTDOSE", "RTIMAGE", "RTPLAN",
    "RTSTRUCT", "SC", "SM", "US", "XA", "XC",
}
_PIXEL_DATA_ELEMENTS = {"PixelData", "FloatPixelData", "DoubleFloatPixelData"}


def validate_upload(filename: str, content: bytes, max_bytes: int) -> tuple[str, str]:
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Use PNG, JPEG, or DICOM.")
    if len(content) > max_bytes:
        raise ValueError("File exceeds the configured upload size limit.")
    if suffix == ".dcm":
        try:
            ds = pydicom.dcmread(io.BytesIO(content), stop_before_pixels=False)
            if not any(element in ds for element in _PIXEL_DATA_ELEMENTS):
                raise ValueError("DICOM file has no extractable pixel data.")
        except Exception as exc:
            raise ValueError(f"Invalid DICOM file: {exc}") from exc
        return "dicom", suffix
    try:
        Image.open(io.BytesIO(content)).verify()
    except Exception as exc:
        raise ValueError("Invalid or corrupt image file.") from exc
    return "image", suffix


def _check_requested_modality(ds: pydicom.Dataset, requested_modality: str | None) -> str | None:
    if requested_modality is None:
        return None
    if requested_modality not in {"xray", "mri"}:
        raise ValueError("Requested modality must be xray or mri.")

    dicom_modality = str(getattr(ds, "Modality", "")).strip().upper()
    if requested_modality == "xray":
        expected = _XRAY_MODALITIES
    else:
        expected = _MRI_MODALITIES

    if dicom_modality in expected:
        return None
    if not dicom_modality:
        return "DICOM Modality is missing; requested modality could not be verified."
    if dicom_modality in _KNOWN_MODALITIES:
        raise ValueError(
            f"DICOM Modality {dicom_modality} is incompatible with requested "
            f"{requested_modality}."
        )
    return (
        f"DICOM Modality {dicom_modality!r} is non-standard or unrecognized; "
        "requested modality could not be verified."
    )


def _normalize_to_uint8(pixels: np.ndarray) -> np.ndarray:
    values = np.asarray(pixels, dtype=np.float64)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("DICOM pixel data is empty or contains non-finite values.")
    low = float(values.min())
    high = float(values.max())
    if high <= low:
        return np.zeros(values.shape, dtype=np.uint8)
    normalized = (values - low) / (high - low)
    return np.rint(np.clip(normalized, 0.0, 1.0) * 255.0).astype(np.uint8)


def _dicom_frame(ds: pydicom.Dataset) -> tuple[np.ndarray, int, int, int, int]:
    if not any(element in ds for element in _PIXEL_DATA_ELEMENTS):
        raise ValueError("DICOM file has no pixel data.")
    try:
        rows = int(ds.Rows)
        columns = int(ds.Columns)
        frame_count = int(getattr(ds, "NumberOfFrames", 1) or 1)
        samples_per_pixel = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("DICOM image dimensions or pixel layout are missing or invalid.") from exc
    if rows < 1 or columns < 1 or frame_count < 1:
        raise ValueError("DICOM image dimensions and frame count must be positive.")
    if rows > MAX_DICOM_DIMENSION or columns > MAX_DICOM_DIMENSION:
        raise ValueError("DICOM image dimension exceeds the configured safety limit.")
    if samples_per_pixel not in {1, 3}:
        raise ValueError("Only monochrome and three-channel DICOM images are supported.")
    if rows * columns * frame_count * samples_per_pixel > MAX_DICOM_DECODED_PIXELS:
        raise ValueError("DICOM pixel data exceeds the configured memory safety limit.")

    try:
        decoded = np.asarray(ds.pixel_array)
    except Exception as exc:
        raise ValueError(f"DICOM pixel data could not be decoded: {exc}") from exc
    if not np.isfinite(decoded).all():
        raise ValueError("DICOM pixel data contains non-finite values.")

    if samples_per_pixel == 1:
        expected_shape = (rows, columns) if frame_count == 1 else (frame_count, rows, columns)
    else:
        expected_shape = (
            (rows, columns, samples_per_pixel)
            if frame_count == 1
            else (frame_count, rows, columns, samples_per_pixel)
        )
    if decoded.shape != expected_shape:
        raise ValueError(
            f"DICOM pixel array shape {decoded.shape} does not match expected "
            f"layout {expected_shape}."
        )
    selected_index = frame_count // 2
    frame = decoded if frame_count == 1 else decoded[selected_index]
    return frame, rows, columns, frame_count, selected_index


def _dicom_to_rgb(ds: pydicom.Dataset) -> tuple[Image.Image, dict, str | None]:
    warning = None
    pixels, rows, columns, frame_count, selected_index = _dicom_frame(ds)
    samples_per_pixel = int(getattr(ds, "SamplesPerPixel", 1) or 1)
    photometric = str(getattr(ds, "PhotometricInterpretation", "")).strip().upper()

    if samples_per_pixel == 1:
        # pydicom chooses a Modality LUT when present, otherwise Rescale Slope/Intercept.
        modality_pixels = apply_modality_lut(pixels, ds)
        if not np.isfinite(modality_pixels).all():
            raise ValueError("DICOM modality transformation produced non-finite values.")

        has_voi = (
            "VOILUTSequence" in ds
            or ("WindowCenter" in ds and "WindowWidth" in ds)
        )
        display_pixels = (
            apply_voi_lut(modality_pixels, ds, index=0, prefer_lut=True)
            if has_voi
            else modality_pixels
        )
        gray = _normalize_to_uint8(display_pixels)
        if photometric == "MONOCHROME1":
            gray = 255 - gray
        elif photometric not in {"", "MONOCHROME2"}:
            warning = (
                f"Unexpected monochrome photometric interpretation {photometric!r}; "
                "pixels were processed as MONOCHROME2."
            )
        image = Image.fromarray(gray).convert("RGB")
    else:
        if photometric not in {"RGB", "YBR_FULL", "YBR_FULL_422", "YBR_PARTIAL_420"}:
            warning = (
                f"Unrecognized color photometric interpretation {photometric!r}; "
                "pixels were converted using RGB luminance."
            )
        color = _normalize_to_uint8(pixels)
        image = Image.fromarray(color).convert("RGB").convert("L").convert("RGB")

    return image, {
        "width": columns,
        "height": rows,
        "dicom_metadata": {
            "Modality": str(getattr(ds, "Modality", "")),
            "PatientID": "Pseudonymous reference only",
            "StudyDate": str(getattr(ds, "StudyDate", "")),
            "Rows": rows,
            "Columns": columns,
            "NumberOfFrames": frame_count,
            "SelectedFrameIndex": selected_index,
        },
        "normalized": True,
    }, warning


def preprocess_image(
    path: str,
    requested_modality: str | None = None,
) -> tuple[np.ndarray, dict]:
    suffix = Path(path).suffix.lower()
    modality_warning = None
    if suffix == ".dcm":
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=False)
        except Exception as exc:
            raise ValueError(f"Invalid DICOM file: {exc}") from exc
        modality_warning = _check_requested_modality(ds, requested_modality)
        image, metadata, pixel_warning = _dicom_to_rgb(ds)
        modality_warning = modality_warning or pixel_warning
    else:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        metadata = {
            "width": image.width,
            "height": image.height,
            "dicom_metadata": None,
            "normalized": True,
        }

    image = ImageOps.contain(image, (1024, 1024))
    arr = np.asarray(image).astype(np.float32) / 255.0
    if modality_warning:
        metadata["modality_warning"] = modality_warning
    return arr, metadata
