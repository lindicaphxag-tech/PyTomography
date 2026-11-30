import numpy as np
import pytest

from pytomography.io.SPECT.dicom_series import FrameMeta, dicom_series

pydicom = pytest.importorskip("pydicom")


def _write_slice(path, index, frame_time, window, head):
    ds = pydicom.Dataset()
    ds.Rows = 4
    ds.Columns = 4
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = (np.full((4, 4), index + 1, dtype=np.uint16)).tobytes()
    ds.FrameReferenceTime = frame_time
    ds.EnergyWindowName = window
    ds.DetectorInformationSequence = [head]
    ds.save_as(path, write_like_original=False)


def test_frames_ordered_by_reference_time(tmp_path):
    _write_slice(tmp_path / "a.dcm", 0, frame_time=30.0, window="w1", head="head1")
    _write_slice(tmp_path / "b.dcm", 1, frame_time=10.0, window="w2", head="head2")
    data, meta = dicom_series(tmp_path)
    assert data.shape == (2, 4, 4)
    assert [m.frame_reference_time for m in meta] == [10.0, 30.0]
    assert meta[0].energy_window == "w2" and meta[0].detector_head == "head2"
    assert data[0, 0, 0] == 2.0


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        dicom_series(tmp_path)


def test_frame_meta_fields():
    m = FrameMeta(frame_reference_time=1.0, energy_window="w", detector_head="h")
    assert m.frame_reference_time == 1.0
