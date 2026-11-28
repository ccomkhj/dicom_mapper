"""Shared test fixtures for dicom_mapper.

``synthetic_mr_series`` builds minimal but highdicom-valid single-frame MR
datasets (known SOPInstanceUIDs + geometry) so SEG/SR builders can be
round-tripped in memory without a real study or PACS.

``write_seg_nrrd`` writes a 3D Slicer segmentation by hand, so the
``SegmentN_*`` header fields are exactly the ones Slicer writes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid


def _build_series(n=3, rows=8, cols=8, sy=1.0, sx=1.0, sz=3.0):
    """Return ``n`` z-ascending MR datasets sharing study/series/frame UIDs."""
    study_uid, series_uid, frame_uid = (
        generate_uid(), generate_uid(), generate_uid(),
    )
    datasets = []
    for i in range(n):
        file_meta = FileMetaDataset()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.MediaStorageSOPClassUID = MRImageStorage
        file_meta.MediaStorageSOPInstanceUID = generate_uid()

        ds = Dataset()
        ds.file_meta = file_meta
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.PatientID = "P1"
        ds.PatientName = "Test^Case"
        ds.PatientBirthDate = ""
        ds.PatientSex = ""
        ds.StudyDate = "20240101"
        ds.StudyTime = "000000"
        ds.AccessionNumber = ""
        ds.StudyID = ""
        ds.SeriesNumber = 1
        ds.ReferringPhysicianName = ""
        ds.ContentDate = "20240101"
        ds.ContentTime = "000000"
        ds.Modality = "MR"
        ds.Rows = rows
        ds.Columns = cols
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0.0, 0.0, float(i) * sz]
        ds.PixelSpacing = [sy, sx]
        ds.SliceThickness = sz
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelData = np.zeros((rows, cols), dtype=np.uint16).tobytes()
        ds.InstanceNumber = i + 1
        datasets.append(ds)
    return datasets


@pytest.fixture
def synthetic_mr_series():
    """Factory fixture: call to build a synthetic MR series."""
    return _build_series


def _write_seg_nrrd(
    path: Path,
    array: np.ndarray,
    segments: list[tuple[str, int, int]],
    *,
    spacing=(1.0, 1.0, 3.0),
    origin=(0.0, 0.0, 0.0),
    space: str = "left-posterior-superior",
    omit_fields: tuple[str, ...] = (),
) -> None:
    """Write a 3D Slicer segmentation (``.seg.nrrd``) as raw NRRD by hand.

    Args:
        array: numpy-ordered voxels, (Z, Y, X) for one layer or
            (Z, Y, X, layer) for several (layer is the fastest axis on disk).
        segments: ``(name, label value, layer)`` per segment, written as the
            ``SegmentN_*`` fields Slicer writes.
        spacing, origin: sitk-ordered (x, y, z) LPS geometry of the grid.
        space: ``right-anterior-superior`` writes the same physical grid with
            RAS-signed directions and origin.
        omit_fields: header keys to leave out (e.g. ``Segment0_LabelValue``).
    """
    if space == "right-anterior-superior":
        directions = (-spacing[0], -spacing[1], spacing[2])
        origin = (-origin[0], -origin[1], origin[2])
    else:
        directions = spacing
    axes = f"({directions[0]},0,0) (0,{directions[1]},0) (0,0,{directions[2]})"
    if array.ndim == 4:
        z, y, x, layers = array.shape
        geometry = [
            "dimension: 4",
            f"sizes: {layers} {x} {y} {z}",
            f"space directions: none {axes}",
            "kinds: list domain domain domain",
        ]
    else:
        z, y, x = array.shape
        geometry = [
            "dimension: 3",
            f"sizes: {x} {y} {z}",
            f"space directions: {axes}",
            "kinds: domain domain domain",
        ]
    fields = {}
    for i, (name, label, layer) in enumerate(segments):
        fields[f"Segment{i}_ID"] = f"Segment_{i + 1}"
        fields[f"Segment{i}_Name"] = name
        fields[f"Segment{i}_LabelValue"] = label
        fields[f"Segment{i}_Layer"] = layer
    header = [
        "NRRD0004",
        "type: unsigned char",
        "encoding: raw",
        f"space: {space}",
        *geometry,
        f"space origin: ({origin[0]},{origin[1]},{origin[2]})",
        *(f"{k}:={v}" for k, v in fields.items() if k not in omit_fields),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        ("\n".join(header) + "\n\n").encode() + array.astype(np.uint8).tobytes()
    )


@pytest.fixture
def write_seg_nrrd():
    """Factory fixture: write a synthetic 3D Slicer ``.seg.nrrd``."""
    return _write_seg_nrrd
