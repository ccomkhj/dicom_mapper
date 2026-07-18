"""Shared test fixtures for dicom_mapper.

``synthetic_mr_series`` builds minimal but highdicom-valid single-frame MR
datasets (known SOPInstanceUIDs + geometry) so SEG/SR builders can be
round-tripped in memory without a real study or PACS.
"""

from __future__ import annotations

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
