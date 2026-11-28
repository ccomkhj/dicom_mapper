#!/usr/bin/env python3
"""DICOM-aware overlay → PNG mask converter.

Replaces ``process_overlay_to_masks.py`` for the production pipeline. The old
script voxelized STL meshes in mesh-local LPS coordinates with a hardcoded
0.5 mm pitch and saved PNGs indexed by the mesh's bounding-box-relative z
slices — which silently misaligned with the T2 grid by whatever offset the
mesh's bounding box happened to have in patient space.

This script:

1. Matches overlay directories with MRI Series UIDs from the parquet metadata
   (same as before).
2. **For each matched case, looks up the T2 DICOM series and reads its origin /
   spacing / direction / size to build a SimpleITK reference image.**
3. **Transforms the STL mesh into T2 voxel space via
   ``SimpleITK.TransformPhysicalPointToContinuousIndex`` and rasterizes
   directly into the T2 grid** using
   :func:`dicom_mapper.processing.mesh_rasterization.rasterize_mesh_into_reference`.
4. Saves one PNG per T2 slice (``0000.png`` through
   ``(num_t2_slices-1):04d.png``), so downstream alignment in
   ``service.mapping.CaseAligner.align_case`` can keep its existing
   index-paired copy logic and produce correctly-aligned masks.

Empty slices ARE saved as zero-valued PNGs so the directory contains a
contiguous slice index range. This matches the contract that the segmentation
dataset loader assumes (see
``cancer_detector/mri/data/datasets/segmentation.py:_load_mask`` which falls
back to a zero array when a file is missing — explicit zero PNGs make the
intent visible on disk instead of relying on the loader's silent fallback).

Usage::

    python tools/preprocessing/process_overlay_aligned.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pydicom
import SimpleITK as sitk
from PIL import Image
from tqdm import tqdm

# Make the package import path work whether this is run as a module or a script.
_THIS = Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parents[2]))

from dicom_mapper.io.dicom import (
    extract_slice_locations_from_dicom,
    direction_from_image_orientation,
)
from dicom_mapper.processing.mesh_rasterization import (
    rasterize_mesh_into_reference,
    reference_image_from_geometry,
)
from tools.preprocessing.process_overlay_to_masks import (
    load_series_uids_from_parquet,
    match_overlay_dirs_with_series,
    load_stl_mesh,
    parse_fcsv_biopsy_coords,
)


def build_series_uid_index(t2_root: Path, class_num: int) -> Dict[str, Path]:
    """Index ``series_uid -> series_dir`` for one class.

    Walks the class subtree once and reads one DICOM per series directory to
    extract its ``SeriesInstanceUID``. Lets the per-overlay loop in ``main``
    do an O(1) lookup instead of an O(tree_size) ``rglob`` per case.
    """
    index: Dict[str, Path] = {}
    class_dir = t2_root / f"class{class_num}"
    if not class_dir.exists():
        return index
    for series_dir in class_dir.rglob("*"):
        if not series_dir.is_dir():
            continue
        dcm = next(series_dir.glob("*.dcm"), None)
        if dcm is None:
            continue
        try:
            ds = pydicom.dcmread(str(dcm), stop_before_pixels=True)
        except Exception:
            continue
        uid = str(getattr(ds, "SeriesInstanceUID", ""))
        if uid:
            index[uid] = series_dir
    return index


def build_t2_reference(dicom_dir: Path) -> Optional[sitk.Image]:
    """Build a SimpleITK reference image from a T2 DICOM directory."""
    slice_locs, meta = extract_slice_locations_from_dicom(dicom_dir)
    if not slice_locs or not meta:
        return None
    if "Origin" not in meta:
        return None

    rows = int(meta["Rows"])
    cols = int(meta["Columns"])
    num_slices = len(slice_locs)
    pixel_spacing = meta["PixelSpacing"]
    slice_thickness = float(meta.get("SliceThickness", 1.0))

    # Origin of voxel (0, 0, 0) = the lowest-z slice's ImagePositionPatient.
    # extract_slice_locations_from_dicom already sorts files by z and returns the
    # lowest-z slice's metadata, so meta["Origin"] is the full 3D origin we want.
    # For oblique acquisitions (col_dir.z != 0), per-slice IPP varies in y as well
    # as z, so we must use the FULL origin tuple — overriding only z would
    # silently introduce a y-offset that propagates into a multi-voxel z-shift
    # via the oblique direction matrix.
    origin = (float(meta["Origin"][0]), float(meta["Origin"][1]), float(meta["Origin"][2]))

    direction = direction_from_image_orientation(
        meta.get("ImageOrientationPatient", [1, 0, 0, 0, 1, 0])
    )
    spacing = (float(pixel_spacing[0]), float(pixel_spacing[1]), slice_thickness)
    return reference_image_from_geometry(
        origin=origin, spacing=spacing, direction=direction, size=(cols, rows, num_slices)
    )


def save_volume_as_pngs(volume: np.ndarray, output_dir: Path) -> int:
    """Save a (Nz, Ny, Nx) uint8 volume as one PNG per z-slice.

    Empty slices are still saved as zero PNGs so the slice index range is
    contiguous. Returns the count of non-empty slices.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    num_nonempty = 0
    for i in range(volume.shape[0]):
        slice_data = volume[i]
        Image.fromarray(slice_data.astype(np.uint8)).save(output_dir / f"{i:04d}.png")
        if slice_data.any():
            num_nonempty += 1
    return num_nonempty


def process_overlay_directory(
    overlay_dir: Path,
    output_base_dir: Path,
    series_uid_index: Dict[str, Path],
    class_num: int,
    patient_number: str,
    series_uid: str,
) -> Dict:
    """Process a single overlay → DICOM-aligned PNG masks for that case.

    ``series_uid_index`` is a precomputed ``series_uid -> dicom_dir`` map for
    the relevant T2 class subtree (see :func:`build_series_uid_index`). Avoids
    a per-case ``rglob`` over the whole DICOM tree.
    """
    stats = {
        "stl_files_found": 0,
        "stl_files_processed": 0,
        "fcsv_files_found": 0,
        "fcsv_files_processed": 0,
        "slices_created": 0,
        "t2_not_found": False,
    }

    case_dir = output_base_dir / f"class{class_num}" / f"case_{patient_number}"
    series_dir = case_dir / series_uid

    data_dir = overlay_dir / "Data"
    if not data_dir.exists():
        return stats

    t2_dicom_dir = series_uid_index.get(series_uid)
    if t2_dicom_dir is None:
        stats["t2_not_found"] = True
        return stats

    t2_reference = build_t2_reference(t2_dicom_dir)
    if t2_reference is None:
        stats["t2_not_found"] = True
        return stats

    stl_files = list(data_dir.glob("*.STL")) + list(data_dir.glob("*.stl"))
    stats["stl_files_found"] = len(stl_files)

    for stl_file in stl_files:
        mesh = load_stl_mesh(stl_file)
        if mesh is None:
            continue

        try:
            volume = rasterize_mesh_into_reference(mesh, t2_reference)
        except Exception as exc:
            print(f"    Warning: rasterization failed for {stl_file.name}: {type(exc).__name__}: {exc}")
            continue

        mask_name = stl_file.stem.lower().replace(" ", "_")
        mask_output_dir = series_dir / mask_name
        n = save_volume_as_pngs(volume, mask_output_dir)
        stats["slices_created"] += n
        stats["stl_files_processed"] += 1

    fcsv_files = list(data_dir.glob("*.fcsv"))
    stats["fcsv_files_found"] = len(fcsv_files)

    biopsies_data = []
    for fcsv_file in fcsv_files:
        info = parse_fcsv_biopsy_coords(fcsv_file)
        if info:
            biopsies_data.append(info)
            stats["fcsv_files_processed"] += 1

    if biopsies_data:
        case_dir.mkdir(parents=True, exist_ok=True)
        biopsies_json = case_dir / "biopsies.json"
        existing = []
        if biopsies_json.exists():
            with biopsies_json.open() as f:
                existing = json.load(f)
        for b in biopsies_data:
            b["series_uid"] = series_uid
        with biopsies_json.open("w") as f:
            json.dump(existing + biopsies_data, f, indent=2)

    mrml_files = list(overlay_dir.glob("*.mrml"))
    if mrml_files:
        series_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mrml_files[0], series_dir / "scene.mrml")

    return stats


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. Mirrors the layout of the old script's main().

    Defaults write to ``data/processed_seg_v3`` so the new (correctly-aligned)
    artifacts can be compared against the legacy ``data/processed_seg`` /
    ``data/aligned_v2`` lineage without overwriting it. Pass
    ``--output-dir data/processed_seg`` to overwrite v2 in place.
    """
    parser = argparse.ArgumentParser(description="DICOM-aligned overlay → mask conversion")
    parser.add_argument("--parquet-dir", default="data/splitted_images",
                        help="Class-organised parquet directory")
    parser.add_argument("--overlay-dir", default="data/overlay/Biopsy Overlays (3D Slicer)",
                        help="Root directory containing overlay subdirectories")
    parser.add_argument("--output-dir", default="data/processed_seg_v3",
                        help="Output processed_seg directory (default: data/processed_seg_v3)")
    parser.add_argument("--t2-root", default="data/nbia",
                        help="Root directory containing T2 DICOM series")
    args = parser.parse_args(argv)

    parquet_dir = args.parquet_dir
    overlay_base_dir = args.overlay_dir
    output_base_dir = Path(args.output_dir)
    t2_root = Path(args.t2_root)

    print("=" * 80)
    print("Overlay Data Processing (DICOM-aligned)")
    print(f"  output: {output_base_dir}")
    print("=" * 80)

    series_info_map = load_series_uids_from_parquet(parquet_dir)
    if not series_info_map:
        print("No series UIDs found — exiting.")
        return 1

    matched_dirs = match_overlay_dirs_with_series(overlay_base_dir, series_info_map)
    if not matched_dirs:
        print("No overlay directories matched — exiting.")
        return 1

    aggregate = {
        "cases_processed": 0,
        "stl_files_processed": 0,
        "slices_created": 0,
        "fcsv_files_processed": 0,
        "t2_not_found": 0,
    }

    output_base_dir.mkdir(parents=True, exist_ok=True)

    # Build a series_uid -> DICOM dir index per class once instead of rglob'ing
    # the whole tree per case. Indexes are lazy: only built for classes that
    # actually appear in matched_dirs.
    series_indexes: Dict[int, Dict[str, Path]] = {}

    for overlay_dir_str, info in tqdm(matched_dirs.items(), desc="Cases"):
        class_num = int(info["class"])
        if class_num not in series_indexes:
            series_indexes[class_num] = build_series_uid_index(t2_root, class_num)
        stats = process_overlay_directory(
            overlay_dir=Path(overlay_dir_str),
            output_base_dir=output_base_dir,
            series_uid_index=series_indexes[class_num],
            class_num=class_num,
            patient_number=str(info["patient_number"]),
            series_uid=str(info["series_uid"]),
        )
        if stats["t2_not_found"]:
            aggregate["t2_not_found"] += 1
            continue
        aggregate["cases_processed"] += 1
        aggregate["stl_files_processed"] += stats["stl_files_processed"]
        aggregate["slices_created"] += stats["slices_created"]
        aggregate["fcsv_files_processed"] += stats["fcsv_files_processed"]

    print(f"\nDone.")
    for k, v in aggregate.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
