from io import BytesIO
import numpy as np
import pytest
from PIL import Image
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
from pydicom.pixels import apply_modality_lut, apply_voi_lut

from app.services.image_service import _dicom_to_rgb, preprocess_image, validate_upload


def write_dicom(
    path,
    pixels,
    *,
    photometric="MONOCHROME2",
    modality="CR",
    frames=1,
    slope=None,
    intercept=None,
    window_center=None,
    window_width=None,
    modality_lut=None,
    voi_lut=None,
    include_pixels=True,
):
    pixels = np.asarray(pixels)
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    meta.ImplementationClassUID = generate_uid()
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID = meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
    if pixels.ndim == 3 and pixels.shape[-1] == 3:
        ds.Rows, ds.Columns = pixels.shape[:2]
    else:
        ds.Rows, ds.Columns = pixels.shape[-2:]
    if modality is not None:
        ds.Modality = modality
    ds.PhotometricInterpretation = photometric
    ds.SamplesPerPixel = 3 if pixels.ndim >= 3 and pixels.shape[-1] == 3 else 1
    if ds.SamplesPerPixel == 3:
        ds.PlanarConfiguration = 0
    ds.BitsAllocated = 8 if pixels.dtype == np.uint8 else 16
    ds.BitsStored = ds.BitsAllocated
    ds.HighBit = ds.BitsStored - 1
    ds.PixelRepresentation = 0
    if frames > 1:
        ds.NumberOfFrames = str(frames)
    if slope is not None:
        ds.RescaleSlope = str(slope)
    if intercept is not None:
        ds.RescaleIntercept = str(intercept)
    if window_center is not None:
        ds.WindowCenter = str(window_center)
    if window_width is not None:
        ds.WindowWidth = str(window_width)
    if modality_lut is not None:
        item = Dataset()
        item.LUTDescriptor = [len(modality_lut), 0, 8]
        item.ModalityLUTType = "US"
        item.LUTData = np.asarray(modality_lut, dtype="<u2").tobytes()
        ds.ModalityLUTSequence = Sequence([item])
    if voi_lut is not None:
        item = Dataset()
        item.LUTDescriptor = [len(voi_lut), 0, 8]
        item.LUTExplanation = "test"
        item.LUTFunction = "LINEAR"
        item.LUTData = np.asarray(voi_lut, dtype="<u2").tobytes()
        ds.VOILUTSequence = Sequence([item])
    if include_pixels:
        dtype = np.uint8 if ds.BitsAllocated == 8 else np.dtype("<u2")
        ds.PixelData = pixels.astype(dtype, copy=False).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return ds


def test_png_validation():
    output = BytesIO()
    Image.new("RGB", (16, 16), "white").save(output, "PNG")
    kind, suffix = validate_upload("test.png", output.getvalue(), 10_000_000)
    assert kind == "image"
    assert suffix == ".png"


def test_invalid_png():
    try:
        validate_upload("test.png", b"not an image", 10_000_000)
    except ValueError as exc:
        assert "Invalid" in str(exc)
    else:
        raise AssertionError("Invalid image accepted")


@pytest.mark.parametrize("image_format,suffix", [("PNG", ".png"), ("JPEG", ".jpg")])
def test_standard_image_preprocessing_is_preserved(tmp_path, image_format, suffix):
    path = tmp_path / f"image{suffix}"
    Image.new("RGB", (20, 12), (80, 120, 160)).save(path, format=image_format)

    image, metadata = preprocess_image(str(path))

    assert image.shape[1] == 1024
    assert image.shape[0] == 614
    assert metadata["width"] == 20
    assert metadata["height"] == 12
    assert image.dtype == np.float32
    assert metadata["dicom_metadata"] is None


@pytest.mark.parametrize("photometric", ["MONOCHROME1", "MONOCHROME2"])
def test_monochrome_photometric_interpretations(tmp_path, photometric):
    path = tmp_path / f"{photometric}.dcm"
    pixels = np.array([[0, 50], [100, 150]], dtype=np.uint16)
    write_dicom(path, pixels, photometric=photometric)

    import pydicom

    dicom_image, _, _ = _dicom_to_rgb(pydicom.dcmread(path))
    gray = np.asarray(dicom_image)[:, :, 0]

    if photometric == "MONOCHROME1":
        assert gray[0, 0] > gray[-1, -1]
    else:
        assert gray[0, 0] < gray[-1, -1]


def test_rescale_slope_intercept_and_windowing_are_applied_once(tmp_path):
    path = tmp_path / "rescale-window.dcm"
    pixels = np.array([[0, 25, 50, 75, 100]], dtype=np.uint16)
    write_dicom(
        path,
        pixels,
        slope=2,
        intercept=-10,
        window_center=50,
        window_width=80,
    )
    import pydicom

    ds = pydicom.dcmread(path)
    transformed = apply_modality_lut(pixels, ds)
    transformed = apply_voi_lut(transformed, ds)
    expected = np.rint(
        (transformed - transformed.min())
        / (transformed.max() - transformed.min())
        * 255
    ).astype(np.uint8)

    dicom_image, _, _ = _dicom_to_rgb(ds)
    image = np.asarray(dicom_image)

    np.testing.assert_array_equal(image[0, :, 0], expected[0])


@pytest.mark.parametrize("lut_name,lut_values", [
    ("modality_lut", [0, 50, 160, 255]),
    ("voi_lut", [0, 60, 170, 255]),
])
def test_modality_and_voi_luts_are_applied(tmp_path, lut_name, lut_values):
    path = tmp_path / f"{lut_name}.dcm"
    pixels = np.array([[0, 1, 2, 3]], dtype=np.uint8)
    write_dicom(path, pixels, **{lut_name: lut_values})
    import pydicom

    ds = pydicom.dcmread(path)
    expected = pixels
    if lut_name == "modality_lut":
        expected = apply_modality_lut(expected, ds)
    else:
        expected = apply_voi_lut(expected, ds)
    expected = np.rint(
        (expected - expected.min()) / (expected.max() - expected.min()) * 255
    ).astype(np.uint8)

    dicom_image, _, _ = _dicom_to_rgb(ds)
    image = np.asarray(dicom_image)

    np.testing.assert_array_equal(image[0, :, 0], expected[0])


def test_multiframe_dicom_uses_middle_frame_and_records_index(tmp_path):
    path = tmp_path / "multiframe.dcm"
    pixels = np.array(
        [
            [[0, 0], [0, 0]],
            [[0, 50], [100, 200]],
            [[255, 255], [255, 255]],
        ],
        dtype=np.uint8,
    )
    write_dicom(path, pixels, frames=3)

    import pydicom

    dicom_image, metadata, _ = _dicom_to_rgb(pydicom.dcmread(path))
    image = np.asarray(dicom_image)

    assert metadata["dicom_metadata"]["NumberOfFrames"] == 3
    assert metadata["dicom_metadata"]["SelectedFrameIndex"] == 1
    assert image[0, 0, 0] < image[-1, -1, 0]


def test_color_dicom_is_converted_to_grayscale_with_luminance(tmp_path):
    path = tmp_path / "rgb.dcm"
    pixels = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    write_dicom(path, pixels, photometric="RGB")

    import pydicom

    dicom_image, _, _ = _dicom_to_rgb(pydicom.dcmread(path))
    gray = np.asarray(dicom_image)[:, :, 0]

    assert gray[0, 1] > gray[0, 0] > gray[0, 2]
    assert gray[0, 0] == pytest.approx(76, abs=1)
    assert gray[0, 1] == pytest.approx(150, abs=1)
    assert gray[0, 2] == pytest.approx(29, abs=1)


@pytest.mark.parametrize(
    "dicom_modality,warning_text",
    [(None, "is missing"), ("ZZ", "non-standard or unrecognized")],
)
def test_missing_or_unrecognized_dicom_modality_is_allowed_with_warning(
    tmp_path,
    dicom_modality,
    warning_text,
):
    path = tmp_path / "unknown-modality.dcm"
    write_dicom(
        path,
        np.array([[1, 2], [3, 4]], dtype=np.uint16),
        modality=dicom_modality,
    )

    _, metadata = preprocess_image(str(path), requested_modality="mri")

    assert warning_text in metadata["modality_warning"]


def test_missing_dicom_pixel_data_is_rejected(tmp_path):
    path = tmp_path / "missing-pixels.dcm"
    write_dicom(
        path,
        np.array([[1, 2], [3, 4]], dtype=np.uint16),
        include_pixels=False,
    )

    with pytest.raises(ValueError, match="no extractable pixel data"):
        validate_upload(path.name, path.read_bytes(), 10_000)


def test_invalid_dicom_and_nonfinite_pixels_are_rejected(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Invalid DICOM"):
        validate_upload("bad.dcm", b"not DICOM", 10_000)

    class NonFiniteDataset:
        Rows = 1
        Columns = 2
        SamplesPerPixel = 1
        Modality = "CR"
        PhotometricInterpretation = "MONOCHROME2"

        def __contains__(self, _):
            return True

        @property
        def pixel_array(self):
            return np.array([[0.0, np.nan]])

    monkeypatch.setattr("app.services.image_service.pydicom.dcmread", lambda *_, **__: NonFiniteDataset())
    with pytest.raises(ValueError, match="non-finite"):
        preprocess_image(str(tmp_path / "nonfinite.dcm"))


def test_dicom_dimensions_are_bounded_before_pixel_decode(tmp_path, monkeypatch):
    class OversizedDataset:
        Rows = 20_000
        Columns = 20_000
        SamplesPerPixel = 1

        def __contains__(self, _):
            return True

        @property
        def pixel_array(self):
            raise AssertionError("Oversized pixels must not be decoded.")

    monkeypatch.setattr("app.services.image_service.pydicom.dcmread", lambda *_, **__: OversizedDataset())
    with pytest.raises(ValueError, match="dimension"):
        preprocess_image(str(tmp_path / "oversized.dcm"))
