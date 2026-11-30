import numpy as np

"""Load a SPECT DICOM series, preserving per-frame metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pydicom


@dataclass(frozen=True)
class FrameMeta:
    frame_reference_time: float
    energy_window: str
    detector_head: str


def _read_series(files: List[Path]) -> Tuple[np.ndarray, List[FrameMeta]]:
    datasets = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    order = sorted(range(len(files)), key=lambda i: float(
        getattr(datasets[i], "FrameReferenceTime", i)
    ))
    frames: List[np.ndarray] = []
    metas: List[FrameMeta] = []
    for i in order:
        ds = pydicom.dcmread(files[i])
        frames.append(ds.pixel_array.astype(np.float32))
        meta = FrameMeta(
            frame_reference_time=float(getattr(ds, "FrameReferenceTime", float(i))),
            energy_window=str(getattr(ds, "EnergyWindowName", "")),
            detector_head=str(getattr(ds, "DetectorInformationSequence", [""])[0]),
        )
        metas.append(meta)
    return np.stack(frames), metas


def dicom_series(path: str | Path) -> Tuple[np.ndarray, List[FrameMeta]]:
    """Load a directory of SPECT DICOM slices, ordered by frame reference time.

    Returns
    -------
    data : np.ndarray
        Shape ``(frames, y, x)``, ordered by frame reference time.
    metadata : list[FrameMeta]
        Per-frame energy window, detector head and frame reference time.
    """
    directory = Path(path)
    files = sorted(directory.glob("*.dcm"))
    if not files:
        raise FileNotFoundError(f"no .dcm files under {directory}")
    return _read_series(files)
