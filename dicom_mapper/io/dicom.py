import pydicom
import shutil
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)

def extract_slice_locations_from_dicom(dicom_dir: Path) -> Tuple[List[float], Dict]:
    """
    Extract per-slice z-positions and rescaling metadata from DICOM files.

    The PNG series produced by ``dicom_converter`` writes slices in z-order, so
    PNG file 0 is the lowest-z slice. The SITK volume built from those PNGs has
    its voxel (0, 0, 0) at the position of the lowest-z slice — therefore the
    metadata we attach to that volume (origin, image-orientation, spacing) MUST
    come from the lowest-z slice. Pre-2026 versions captured metadata from
    whichever DICOM file ``rglob`` returned first, which is filesystem-order
    and non-deterministic across runs. For axial-aligned series the bug was
    invisible (origin x/y constant across slices), but for oblique acquisitions
    the per-slice ImagePositionPatient varies in y/z and the wrong origin
    silently propagated into a multi-voxel mask shift. See
    ``cancer_detector/docs/adc-calc-alignment-bug.md``.
    """
    slice_locations: List[float] = []
    dcm_files = list(dicom_dir.rglob("*.dcm"))
    if not dcm_files:
        return [], {}

    z_dataset_pairs: List[Tuple[float, "pydicom.dataset.FileDataset"]] = []
    for dcm_file in dcm_files:
        try:
            ds = pydicom.dcmread(str(dcm_file), stop_before_pixels=True)
        except Exception as e:
            logger.warning(f"Error reading DICOM file {dcm_file}: {e}")
            continue
        if hasattr(ds, "ImagePositionPatient"):
            z = float(ds.ImagePositionPatient[2])
        elif hasattr(ds, "SliceLocation"):
            z = float(ds.SliceLocation)
        else:
            continue
        z_dataset_pairs.append((z, ds))

    if not z_dataset_pairs:
        return [], {}

    z_dataset_pairs.sort(key=lambda p: p[0])
    slice_locations = sorted({z for z, _ in z_dataset_pairs})
    ds = z_dataset_pairs[0][1]  # lowest-z slice — its metadata defines voxel (0,0,0)

    meta: Dict = {
        "StudyInstanceUID": getattr(ds, "StudyInstanceUID", ""),
        "SeriesInstanceUID": getattr(ds, "SeriesInstanceUID", ""),
        "PatientID": getattr(ds, "PatientID", ""),
        "PixelSpacing": list(ds.PixelSpacing) if hasattr(ds, "PixelSpacing") else [1.0, 1.0],
        "SliceThickness": float(getattr(ds, "SliceThickness", 1.0)),
        "Rows": int(getattr(ds, "Rows", 256)),
        "Columns": int(getattr(ds, "Columns", 256)),
        "RescaleSlope": float(getattr(ds, "RescaleSlope", 1.0)),
        "RescaleIntercept": float(getattr(ds, "RescaleIntercept", 0.0)),
    }
    if hasattr(ds, "ImagePositionPatient"):
        meta["Origin"] = [float(x) for x in ds.ImagePositionPatient]
    if hasattr(ds, "ImageOrientationPatient"):
        meta["ImageOrientationPatient"] = [float(x) for x in ds.ImageOrientationPatient]

    return slice_locations, meta


def direction_from_image_orientation(iop: List[float]) -> Tuple[float, ...]:
    """Build the 9-tuple SITK direction matrix from DICOM ImageOrientationPatient.

    DICOM stores ``ImageOrientationPatient`` as 6 numbers: the row direction
    cosine (3 numbers) followed by the column direction cosine (3 numbers).
    SITK's ``SetDirection`` wants a row-major flattened 3x3 matrix where
    columns are the row / column / slice direction cosines. The slice
    direction is the cross product of row × column.
    """
    import numpy as np

    iop_floats = [float(x) for x in iop]
    if len(iop_floats) != 6:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    row = np.array(iop_floats[0:3], dtype=float)
    col = np.array(iop_floats[3:6], dtype=float)
    slc = np.cross(row, col)
    matrix = np.column_stack([row, col, slc])
    return tuple(float(x) for x in matrix.flatten())

def load_dicom_series(dicom_dir: Path) -> List[pydicom.dataset.FileDataset]:
    """
    Load a full DICOM series as a list of pydicom datasets, sorted by slice location.
    
    Args:
        dicom_dir: Directory containing DICOM files for a single series.
        
    Returns:
        List of pydicom datasets sorted by z-position.
    """
    datasets = []
    dcm_files = list(dicom_dir.rglob("*.dcm"))
    
    for dcm_file in dcm_files:
        try:
            ds = pydicom.dcmread(str(dcm_file))
            datasets.append(ds)
        except Exception as e:
            logger.warning(f"Error reading DICOM {dcm_file}: {e}")
            continue
            
    # Sort by ImagePositionPatient[2] (Z) or SliceLocation
    def get_z(ds):
        if hasattr(ds, 'ImagePositionPatient'):
            return float(ds.ImagePositionPatient[2])
        elif hasattr(ds, 'SliceLocation'):
            return float(ds.SliceLocation)
        return 0.0
        
    datasets.sort(key=get_z)
    return datasets


def retain_source_series(src_dir: Path, dest_dir: Path) -> List[pydicom.dataset.FileDataset]:
    """Copy a source DICOM series so it survives beyond the extraction tempdir.

    The vendor pipeline extracts into a ``TemporaryDirectory`` that is deleted
    when preprocessing finishes, taking the ordered source datasets with it.
    Downstream SEG/SR construction needs those datasets to reference the study,
    so this copies them into ``dest_dir`` (files gain a ``.dcm`` suffix if they
    lack one, so :func:`load_dicom_series` can reload them) and returns them in
    the same z-sorted order :func:`load_dicom_series` produces.

    Args:
        src_dir: Directory holding the source series' DICOM files.
        dest_dir: Destination directory (created if missing).

    Returns:
        The retained datasets, z-sorted (identical order to reloading
        ``dest_dir`` with :func:`load_dicom_series`).

    Note:
        This is the full-DICOM retention path. A lighter alternative, where
        keeping full DICOMs is undesirable, is a reference-series manifest:
        the ordered SOPInstanceUIDs plus per-slice ImagePositionPatient /
        ImageOrientationPatient / PixelSpacing and the Study/Series UIDs.
        highdicom's SEG builder consumes full datasets, so the manifest path
        suits SR/reference use unless minimal image datasets are reconstructed.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for src_file in sorted(p for p in Path(src_dir).rglob("*") if p.is_file()):
        name = src_file.name
        if not name.lower().endswith(".dcm"):
            name = f"{name}.dcm"
        shutil.copy2(src_file, dest_dir / name)
    return load_dicom_series(dest_dir)
