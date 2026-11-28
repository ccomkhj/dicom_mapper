"""Vendor-bundled MRI ZIP handling: extraction, DICOMDIR parsing, series classification."""

import logging
import os
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pydicom

logger = logging.getLogger(__name__)

# ZIP filename -> case name mapping
ZIP_TO_CASE = {
    "PHilips AMbition 1,5T GL7B.zip": "case_philips_ambition_1.5t",
    "Philips Achieva 3T Prostata GL9.zip": "case_philips_achieva_3t",
    "Philips Elition X 3T Prostata GL9.zip": "case_philips_elition_x_3t",
    "SIEMENS MAGNETOM PRISMA 3T GL8.zip": "case_siemens_prisma_3t",
}


def extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    """Extract ZIP and return the extraction directory."""
    logger.info(f"Extracting {zip_path.name}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


def find_dicomdir(extract_dir: Path) -> Optional[Path]:
    """Find DICOMDIR file in extracted directory."""
    for root, dirs, files in os.walk(extract_dir):
        for f in files:
            if f.upper() == "DICOMDIR":
                return Path(root) / f
    return None


# Patient axis (x, y, z) the slice normal is closest to -> acquisition plane.
_PLANES = ("sagittal", "coronal", "axial")


def series_plane(image_orientation_patient) -> Optional[str]:
    """Acquisition plane of a slice from its ``ImageOrientationPatient``.

    The plane is the patient axis the slice normal (row x column cosine) is
    closest to, so an oblique-axial prostate scan still counts as axial.

    Args:
        image_orientation_patient: the six direction cosines (row, then
            column), or ``None`` / empty when the tag is absent.

    Returns:
        ``"axial"``, ``"sagittal"`` or ``"coronal"``; ``None`` when absent.

    Raises:
        ValueError: the tag is present but is not six numbers.
    """
    if image_orientation_patient is None or len(image_orientation_patient) == 0:
        return None
    iop = np.asarray(image_orientation_patient, dtype=float)
    if iop.shape != (6,):
        raise ValueError(
            f"ImageOrientationPatient must have 6 values, got {image_orientation_patient!r}"
        )
    normal = np.cross(iop[:3], iop[3:])
    return _PLANES[int(np.abs(normal).argmax())]


def _diffusion_b_value(dcm: pydicom.Dataset) -> Optional[float]:
    """Standard DiffusionBValue (0018,9087), or ``None`` when absent."""
    value = getattr(dcm, "DiffusionBValue", None)
    return None if value is None else float(value)


def get_series_info(dicomdir_path: Path) -> list[dict]:
    """Parse DICOMDIR and read first DICOM of each series to get classification tags."""
    ds = pydicom.dcmread(dicomdir_path)

    series_list = []
    current_info = None

    for record in ds.DirectoryRecordSequence:
        if record.DirectoryRecordType == "SERIES":
            if current_info is not None:
                series_list.append(current_info)
            uid = str(getattr(record, "SeriesInstanceUID", ""))
            current_info = {"uid": uid, "count": 0, "first_file": None}
        elif record.DirectoryRecordType == "IMAGE" and current_info is not None:
            current_info["count"] += 1
            if current_info["first_file"] is None:
                ref = getattr(record, "ReferencedFileID", None)
                if ref:
                    if isinstance(ref, pydicom.multival.MultiValue):
                        ref = os.sep.join(ref)
                    current_info["first_file"] = str(ref)

    if current_info is not None:
        series_list.append(current_info)

    dicomdir_parent = dicomdir_path.parent
    result = []

    for series in series_list:
        if not series["first_file"]:
            continue

        dcm_path = dicomdir_parent / series["first_file"]
        if not dcm_path.exists():
            rel_parts = series["first_file"].replace(os.sep, "/").split("/")
            candidates = list(dicomdir_parent.rglob(rel_parts[-1]))
            if candidates:
                dcm_path = candidates[0]
            else:
                logger.warning(f"Could not find DICOM file: {series['first_file']}")
                continue

        try:
            dcm = pydicom.dcmread(dcm_path, stop_before_pixels=True)
        except Exception as e:
            logger.warning(f"Could not read {dcm_path}: {e}")
            continue

        image_type = [str(t).upper() for t in getattr(dcm, "ImageType", [])]

        info = {
            "uid": series["uid"],
            "num_images": series["count"],
            "series_number": getattr(dcm, "SeriesNumber", 0),
            "rows": getattr(dcm, "Rows", 0),
            "columns": getattr(dcm, "Columns", 0),
            "image_type": image_type,
            "scanning_sequence": str(getattr(dcm, "ScanningSequence", "")),
            "echo_time": float(getattr(dcm, "EchoTime", 0)),
            "repetition_time": float(getattr(dcm, "RepetitionTime", 0)),
            "dicom_dir": str(dcm_path.parent),
            "plane": series_plane(getattr(dcm, "ImageOrientationPatient", None)),
            "b_value": _diffusion_b_value(dcm),
        }
        result.append(info)

        logger.debug(
            f"  Series#{info['series_number']}: {info['rows']}x{info['columns']} "
            f"TR={info['repetition_time']:.0f} TE={info['echo_time']:.0f} "
            f"Type={info['image_type']} Imgs={info['num_images']} "
            f"Plane={info['plane']} b={info['b_value']}"
        )

    return result


def classify_series(series_list: list[dict]) -> dict[str, Optional[dict]]:
    """
    Classify series into T2, ADC, and Calc based on DICOM tags.

    Classification rules:
    - ADC: ImageType contains "ADC"
    - Calc/Trace: ImageType contains "TRACEW" or "CALC"
    - T2: ScanningSequence contains "SE", EchoTime > 80, RepetitionTime > 2500,
      axial (see ``series_plane``) and not diffusion-weighted (no b-value > 0).
      The model is trained on axial T2 only, so a study without an axial T2
      yields ``t2 = None``; a series without orientation is never a candidate.
      When multiple candidates remain, selects closest to 512x512.

    Each record must carry the ``get_series_info`` keys, including ``plane``
    and ``b_value``.

    Returns dict with keys 't2', 'adc', 'calc' mapping to series info or None.
    """
    adc = None
    calc = None
    t2_candidates = []
    skipped_planes = []  # planes of T2-weighted series rejected for not being axial

    for s in series_list:
        img_type = s["image_type"]

        if "ADC" in img_type:
            adc = s
            logger.info(
                f"  ADC: Series#{s['series_number']} "
                f"({s['rows']}x{s['columns']}, {s['num_images']} imgs)"
            )
            continue

        if "TRACEW" in img_type or "CALC" in img_type:
            calc = s
            logger.info(
                f"  Calc: Series#{s['series_number']} "
                f"({s['rows']}x{s['columns']}, {s['num_images']} imgs)"
            )
            continue

        scan_seq = s["scanning_sequence"].upper()
        is_t2_weighted = (
            "SE" in scan_seq and s["echo_time"] > 80 and s["repetition_time"] > 2500
        )
        is_diffusion = s["b_value"] is not None and s["b_value"] > 0
        if not is_t2_weighted or is_diffusion:
            continue
        if s["plane"] == "axial":
            t2_candidates.append(s)
        else:
            skipped_planes.append(f"Series#{s['series_number']}={s['plane']}")

    if t2_candidates:
        t2 = min(
            t2_candidates,
            key=lambda s: abs(s["rows"] - 512) + abs(s["columns"] - 512),
        )
        logger.info(
            f"  T2: Series#{t2['series_number']} "
            f"({t2['rows']}x{t2['columns']}, {t2['num_images']} imgs) "
            f"[selected from {len(t2_candidates)} candidates]"
        )
    else:
        t2 = None
        logger.warning(
            "  No axial T2 series found! Non-axial T2-weighted series skipped: "
            f"{', '.join(skipped_planes) or 'none'}"
        )

    if adc is None:
        logger.warning("  No ADC series found!")
    if calc is None:
        logger.info("  No Calc/Trace series found (expected for Philips scanners)")

    return {"t2": t2, "adc": adc, "calc": calc}


def case_name_from_zip(zip_path: Path) -> str:
    """Get case name from ZIP filename, using known mapping or generating one."""
    name = ZIP_TO_CASE.get(zip_path.name)
    if name is None:
        stem = zip_path.stem.lower().replace(" ", "_").replace(",", ".")
        name = f"case_{stem}"
        logger.warning(f"Unknown ZIP {zip_path.name}, using generated name: {name}")
    return name
