import numpy as np
import pydicom
import shutil
from pathlib import Path
from typing import List, Sequence, Tuple, Dict, Optional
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

    iop_floats = [float(x) for x in iop]
    if len(iop_floats) != 6:
        return (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    row = np.array(iop_floats[0:3], dtype=float)
    col = np.array(iop_floats[3:6], dtype=float)
    slc = np.cross(row, col)
    matrix = np.column_stack([row, col, slc])
    return tuple(float(x) for x in matrix.flatten())

def diffusion_b_value(dcm: pydicom.Dataset) -> Optional[float]:
    """The image's diffusion b-value, or ``None`` when it records none.

    Read from the standard DiffusionBValue (0018,9087), else from Siemens'
    private B_value, element 0C of the "SIEMENS MR HEADER" block in group 0019.
    """
    value = getattr(dcm, "DiffusionBValue", None)
    if value is None:
        try:
            value = dcm.private_block(0x0019, "SIEMENS MR HEADER")[0x0C].value
        except KeyError:
            return None
    return float(value)


def select_volume_files(file_names: Sequence[str], highest_b: bool = False) -> List[str]:
    """Reduce one series' files to a single volume: one image per slice position.

    A vendor series is not always one volume. It can carry a non-image object
    (Philips adds a Raw Data Storage instance) and a diffusion series can hold
    several b-values per slice position.

    Precondition: ``file_names`` are the files of one series, all images in it
    sharing one ImageOrientationPatient.
    Postcondition: each returned file has an ImagePositionPatient, no two share
    one, and they are ordered along the slice normal (row x column direction),
    which is the order SimpleITK needs to place the volume.

    Args:
        file_names: The series' files.
        highest_b: When positions repeat, keep only the images with the highest
            DiffusionBValue. Without it a repeated position is an error.

    Raises:
        ValueError: no image in the series; positions repeat and ``highest_b``
            is off, an image lacks a b-value, or positions still repeat within
            the highest b-value.
    """
    images = []
    orientations = set()
    for name in file_names:
        ds = pydicom.dcmread(name, stop_before_pixels=True)
        if "ImagePositionPatient" in ds:
            position = tuple(round(float(v), 3) for v in ds.ImagePositionPatient)
            images.append((name, position, diffusion_b_value(ds)))
            orientations.add(tuple(round(float(v), 4) for v in ds.ImageOrientationPatient))
    if not images:
        raise ValueError("Series has no image with an ImagePositionPatient")
    if len(orientations) != 1:
        raise ValueError(f"Series mixes {len(orientations)} image orientations")

    def repeats(items) -> bool:
        return len({position for _, position, _ in items}) != len(items)

    if repeats(images):
        b_values = sorted({b for _, _, b in images}, key=lambda b: (b is None, b))
        shape = (
            f"{len(images)} images over "
            f"{len({position for _, position, _ in images})} slice positions, "
            f"b-values {b_values}"
        )
        if not highest_b:
            raise ValueError(f"Series is not a single volume: {shape}")
        if None in b_values:
            raise ValueError(f"Cannot pick a b-value, some images have none: {shape}")
        images = [item for item in images if item[2] == b_values[-1]]
        if repeats(images):
            raise ValueError(f"Series repeats positions within b={b_values[-1]}: {shape}")
        logger.info(f"  Multi-b series ({shape}): using b={b_values[-1]:g}")

    row, col = np.array(orientations.pop()).reshape(2, 3)
    normal = np.cross(row, col)
    images.sort(key=lambda item: float(np.dot(normal, item[1])))
    return [name for name, _, _ in images]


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


def retain_source_series(
    src_dir: Path, dest_dir: Path, series_uid: Optional[str] = None,
) -> List[pydicom.dataset.FileDataset]:
    """Copy a source DICOM series so it survives beyond the extraction tempdir.

    The vendor pipeline extracts into a ``TemporaryDirectory`` that is deleted
    when preprocessing finishes, taking the ordered source datasets with it.
    Downstream SEG/SR construction needs those datasets to reference the study,
    so this copies them into ``dest_dir`` (files gain a ``.dcm`` suffix if they
    lack one, so :func:`load_dicom_series` can reload them) and returns them in
    the same z-sorted order :func:`load_dicom_series` produces.

    Args:
        src_dir: Directory holding the source series' DICOM files.
        series_uid: Copy only the images of this SeriesInstanceUID. Required
            when ``src_dir`` holds more than one series, as vendor exports
            that keep a whole study in one folder do.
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
        if series_uid is not None:
            header = pydicom.dcmread(src_file, stop_before_pixels=True)
            if (
                header.get("SeriesInstanceUID") != series_uid
                or "ImagePositionPatient" not in header
            ):
                continue
        name = src_file.name
        if not name.lower().endswith(".dcm"):
            name = f"{name}.dcm"
        shutil.copy2(src_file, dest_dir / name)
    return load_dicom_series(dest_dir)
