import logging
import tempfile
from pathlib import Path
from typing import Mapping, Optional

import click
import numpy as np
import pydicom
import SimpleITK as sitk
from PIL import Image
from pydicom.sr.codedict import codes
from tqdm import tqdm

from dicom_mapper.core.geometry import SeriesInfo, compute_slice_mapping
from dicom_mapper.core.highdicom_creation import create_sc_image, create_segmentation
from dicom_mapper.io.annotations import MASK_CHANNELS, load_case_masks, parse_segment_map
from dicom_mapper.io.dicom import (
    extract_slice_locations_from_dicom,
    load_dicom_series,
    retain_source_series,
)
from dicom_mapper.io.export import PNGExporter
from dicom_mapper.io.vendor import (
    case_name_from_zip,
    classify_series,
    extract_zip,
    find_dicomdir,
    get_series_info,
)
from dicom_mapper.processing.resampling import VolumeResampler
from dicom_mapper.processing.visualization import AlignedVisualizer

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


@click.group()
def cli():
    """DICOM Mapper: Align and Standardize Multi-Modal MRI."""
    pass


@cli.command()
@click.option(
    "--aligned-dir",
    required=True,
    type=click.Path(exists=True),
    help="Directory containing aligned output (e.g. data/aligned_v2)",
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(),
    help="Directory to save visualizations",
)
@click.option("--class-num", type=int, help="Filter by specific class (1-4)")
@click.option("--group", type=str, help="Filter by group directory name (e.g. sample)")
def visualize(aligned_dir, output_dir, class_num, group):
    """Visualize aligned data (Overlays on T2/ADC/Calc)."""
    aligned_path = Path(aligned_dir)
    output_path = Path(output_dir)
    visualizer = AlignedVisualizer()

    if class_num:
        group_dirs = [aligned_path / f"class{class_num}"]
    elif group:
        group_dirs = [aligned_path / group]
    else:
        group_dirs = sorted(
            d for d in aligned_path.iterdir()
            if d.is_dir() and any(d.glob("case_*"))
        )

    for group_dir in group_dirs:
        if not group_dir.exists():
            continue

        case_dirs = sorted(group_dir.glob("case_*"))
        for case_dir in tqdm(case_dirs, desc=f"Visualizing {group_dir.name}"):
            visualizer.visualize_case(case_dir, output_path / group_dir.name)


@cli.command()
@click.option(
    "--input-dir",
    required=True,
    type=click.Path(exists=True),
    help="Root data directory containing 'processed' and 'nbia'",
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(),
    help="Output directory for aligned data",
)
@click.option("--class-num", type=int, help="Filter by specific class (1-4)")
@click.option("--case-id", type=str, help="Process single case ID")
def process(input_dir, output_dir, class_num, case_id):
    """Process cases: Align -> Create DICOM -> Export PNG."""
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    # 1. Discovery
    # We iterate cases found in the T2 processed directory
    processed_root = input_path / "processed"
    if class_num:
        class_dirs = [processed_root / f"class{class_num}"]
    else:
        class_dirs = list(processed_root.glob("class*"))

    for class_dir in class_dirs:
        current_class = int(class_dir.name.replace("class", ""))

        # Filter cases if needed
        case_dirs = list(class_dir.glob("case_*"))
        if case_id:
            case_dirs = [d for d in case_dirs if case_id in d.name]

        for case_dir in tqdm(case_dirs, desc=f"Processing {class_dir.name}"):
            process_single_case(case_dir, input_path, output_path, current_class)


@cli.command("process-vendor")
@click.option(
    "--input-dir",
    required=True,
    type=click.Path(exists=True),
    help="Directory containing vendor ZIP files",
)
@click.option(
    "--output-dir",
    required=True,
    type=click.Path(),
    help="Output directory for aligned data",
)
@click.option(
    "--group-name",
    default="sample",
    help="Group directory name (default: sample)",
)
@click.option(
    "--retain-source-t2",
    is_flag=True,
    default=False,
    help="Also copy the source T2 DICOM series into <case>/t2_source/ so it "
    "survives for later DICOM-SEG/SR export (default: off).",
)
@click.option(
    "--annotations-dir",
    type=click.Path(exists=True, file_okay=False),
    default=None,
    help="Ground truth: one sub-directory per ZIP, named after the ZIP stem, "
    "holding annotation files (accepted formats: dicom_mapper.io.annotations). "
    "Rasterized onto the T2 grid as mask_prostate/mask_target1 instead of zero "
    "masks. Every ZIP needs its sub-directory; an empty one means 'annotated, "
    "nothing found'.",
)
@click.option(
    "--segment-map",
    default=None,
    help="Override how segment names map to masks (requires --annotations-dir), "
    "e.g. 'Segment_1=prostate,Segment_2=target,Urethra=ignore'.",
)
def process_vendor(
    input_dir, output_dir, group_name, retain_source_t2, annotations_dir, segment_map,
):
    """Process vendor-bundled MRI ZIPs into inference-ready aligned format."""
    if segment_map is not None and annotations_dir is None:
        raise click.UsageError("--segment-map requires --annotations-dir")
    try:
        parsed_segment_map = parse_segment_map(segment_map) if segment_map is not None else None
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--segment-map") from exc

    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    zip_files = sorted(input_path.glob("*.zip"))
    if not zip_files:
        logger.error(f"No ZIP files found in {input_path}")
        return

    logger.info(f"Found {len(zip_files)} ZIP files in {input_path}")

    # Checked before any case is processed: with annotations requested, an
    # unannotated ZIP would be indistinguishable from an annotated negative.
    annotation_dirs = {
        z: None if annotations_dir is None else Path(annotations_dir) / z.stem
        for z in zip_files
    }
    missing = [z.name for z, d in annotation_dirs.items() if d is not None and not d.is_dir()]
    if missing:
        raise click.UsageError(
            f"--annotations-dir {annotations_dir} needs a sub-directory named after "
            f"each ZIP stem; missing for: {', '.join(missing)}"
        )

    resampler = VolumeResampler()
    exporter = PNGExporter()
    success_count = 0

    for zip_path in zip_files:
        case_name = case_name_from_zip(zip_path)
        if _process_single_vendor_zip(
            zip_path, case_name, output_path, group_name, resampler, exporter,
            retain_source_t2=retain_source_t2,
            annotation_dir=annotation_dirs[zip_path],
            segment_map=parsed_segment_map,
        ):
            success_count += 1

    logger.info(f"\nProcessed {success_count}/{len(zip_files)} ZIPs successfully")
    logger.info(f"Output: {output_path}")

    if success_count > 0:
        logger.info("Generating metadata.json...")
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "generate_training_metadata",
            Path(__file__).resolve().parents[2] / "tools" / "generate_training_metadata.py",
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.generate_metadata(
            data_dir=output_path,
            output_path=output_path / "metadata.json",
        )


def _process_single_vendor_zip(
    zip_path: Path,
    case_name: str,
    output_root: Path,
    group_name: str,
    resampler: VolumeResampler,
    exporter: PNGExporter,
    retain_source_t2: bool = False,
    annotation_dir: Optional[Path] = None,
    segment_map: Optional[Mapping[str, str]] = None,
) -> bool:
    """Process a single vendor ZIP into the aligned output structure.

    With ``annotation_dir``, the case's masks come from its annotation files
    via :func:`dicom_mapper.io.annotations.load_case_masks` (which also defines
    ``segment_map``); they are loaded before anything is written, so a broken
    annotation raises and leaves no output for the case. Without it the masks
    are all zero.

    Returns ``False`` (after logging) when the ZIP has no DICOMDIR or no T2.
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"Processing: {zip_path.name} -> {case_name}")
    logger.info(f"{'='*60}")

    case_dir = output_root / group_name / case_name

    with tempfile.TemporaryDirectory() as tmpdir:
        extract_dir = Path(tmpdir) / "extracted"
        extract_zip(zip_path, extract_dir)

        dicomdir_path = find_dicomdir(extract_dir)
        if dicomdir_path is None:
            logger.error(f"No DICOMDIR found in {zip_path.name}")
            return False

        series_list = get_series_info(dicomdir_path)
        logger.info(f"Found {len(series_list)} series")

        classified = classify_series(series_list)
        if classified["t2"] is None:
            logger.error(f"No T2 series found for {case_name}, skipping")
            return False

        # Load T2 reference volume
        logger.info("Loading T2 reference volume...")
        t2_volume = resampler.load_dicom_series_as_sitk(
            Path(classified["t2"]["dicom_dir"]),
            series_uid=classified["t2"]["uid"],
        )
        t2_size = t2_volume.GetSize()  # (X, Y, Z)
        num_slices = t2_size[2]
        height, width = t2_size[1], t2_size[0]
        logger.info(f"  T2 volume: {t2_size}, spacing={t2_volume.GetSpacing()}")

        # Ground truth first: a broken annotation must fail before any output.
        if annotation_dir is None:
            masks = {
                channel: np.zeros((num_slices, height, width), dtype=np.uint8)
                for channel in MASK_CHANNELS
            }
        else:
            logger.info(f"Loading annotations from {annotation_dir}...")
            masks = load_case_masks(annotation_dir, t2_volume, segment_map)

        # Export T2
        logger.info("Exporting T2 PNGs...")
        exporter.export_volume_to_png(t2_volume, case_dir / "t2")

        # Opt-in: retain the ordered source T2 DICOM series (it lives in the
        # extraction tempdir, deleted when this block exits) so a later
        # prediction can be exported as SEG/SR referencing the original study.
        if retain_source_t2:
            logger.info("Retaining source T2 DICOM series...")
            retain_source_series(
                Path(classified["t2"]["dicom_dir"]), case_dir / "t2_source",
                series_uid=classified["t2"]["uid"],
            )

        # Process ADC
        if classified["adc"] is not None:
            logger.info("Loading and resampling ADC...")
            adc_volume = resampler.load_dicom_series_as_sitk(
                Path(classified["adc"]["dicom_dir"]),
                series_uid=classified["adc"]["uid"],
            )
            logger.info(
                f"  ADC volume: {adc_volume.GetSize()}, spacing={adc_volume.GetSpacing()}"
            )
            adc_resampled = resampler.resample_to_reference(adc_volume, t2_volume)
            exporter.export_volume_to_png(adc_resampled, case_dir / "adc")
        else:
            logger.info("No ADC series found, skipping")

        # Process Calc
        if classified["calc"] is not None:
            logger.info("Loading and resampling Calc...")
            calc_volume = resampler.load_dicom_series_as_sitk(
                Path(classified["calc"]["dicom_dir"]),
                series_uid=classified["calc"]["uid"],
                highest_b=True,
            )
            logger.info(
                f"  Calc volume: {calc_volume.GetSize()}, spacing={calc_volume.GetSpacing()}"
            )
            calc_resampled = resampler.resample_to_reference(calc_volume, t2_volume)
            exporter.export_volume_to_png(calc_resampled, case_dir / "calc")
        else:
            logger.info("No Calc/Trace series found, skipping")

        for channel, mask in masks.items():
            positive = int(mask.any(axis=(1, 2)).sum())
            logger.info(f"Exporting {channel}: {positive}/{num_slices} positive slices")
            exporter.export_mask_volume_to_png(mask, case_dir / channel)

    logger.info(f"Done: {case_name} ({num_slices} slices, {width}x{height})")
    return True


def load_modality_volume(
    case_id: str,
    class_num: int,
    root_dir: Path,
    modality_processed_name: str,
    modality_dicom_name: str,
    resampler: VolumeResampler,
):
    """
    Helper to load a modality's volume and DICOM datasets.
    
    Uses SimpleITK's native DICOM reader to ensure correct spatial metadata
    (origin, spacing, direction) without manual extraction.
    """
    # 1. Find the processed directory to get the SeriesInstanceUID
    processed_base = (
        root_dir / modality_processed_name / f"class{class_num}" / f"case_{case_id}"
    )
    if not processed_base.exists():
        logger.debug(f"Processed base not found: {processed_base}")
        return None, None

    # Find series subdir (assuming one series per case/modality)
    series_dirs = [d for d in processed_base.iterdir() if d.is_dir()]
    if not series_dirs:
        logger.debug(f"No series dirs found in {processed_base}")
        return None, None
    
    # The series directory name is the SeriesInstanceUID
    target_series_uid = series_dirs[0].name

    # 2. Find DICOM directory
    dicom_root = root_dir / modality_dicom_name / f"class{class_num}"
    
    # Search for DICOM files matching the case
    dicom_files = list(dicom_root.rglob(f"**/*{case_id}*/**/*.dcm"))
    
    if not dicom_files:
        logger.warning(
            f"DICOMs not found for {modality_dicom_name} case {case_id} in {dicom_root}"
        )
        return None, None

    # Find the DICOM directory that matches our target SeriesInstanceUID
    dicom_dir = None
    checked_dirs = set()
    
    for dcm_file in dicom_files:
        parent_dir = dcm_file.parent
        if parent_dir in checked_dirs:
            continue
        checked_dirs.add(parent_dir)
        
        try:
            # Check if this directory contains our target series
            ds = pydicom.dcmread(str(dcm_file), stop_before_pixels=True)
            if getattr(ds, "SeriesInstanceUID", "") == target_series_uid:
                dicom_dir = parent_dir
                break
        except Exception:
            continue
    
    # Fallback to first DICOM directory if no exact match
    if dicom_dir is None:
        dicom_dir = dicom_files[0].parent
        logger.debug(
            f"No exact SeriesInstanceUID match for {target_series_uid}, "
            f"using {dicom_dir}"
        )

    # 3. Load volume using SimpleITK's native DICOM reader
    # This correctly handles all spatial metadata (origin, spacing, direction)
    try:
        volume = resampler.load_dicom_series_as_sitk(dicom_dir)
    except Exception as e:
        logger.warning(f"Failed to load DICOM series from {dicom_dir}: {e}")
        return None, None

    # 4. Also load pydicom datasets for metadata (needed for highdicom output)
    dicoms = load_dicom_series(dicom_dir)
    
    if not dicoms:
        logger.warning(f"Failed to load pydicom datasets from {dicom_dir}")
        return None, None

    return volume, dicoms


def save_sc_series(sc_images: list, output_dir: Path, base_name: str):
    """
    Save a list of SCImage objects to a directory.

    Args:
        sc_images: List of SCImage objects (one per frame).
        output_dir: Directory to save to.
        base_name: Base name for the subdirectory (e.g., 't2_aligned').
    """
    series_dir = output_dir / base_name
    series_dir.mkdir(parents=True, exist_ok=True)
    for idx, sc in enumerate(sc_images):
        sc.save_as(series_dir / f"{idx:04d}.dcm")


def export_sc_series_to_png(sc_images: list, output_dir: Path, exporter):
    """
    Export a list of SCImage objects to PNG files.

    Args:
        sc_images: List of SCImage objects.
        output_dir: Directory to save PNG files.
        exporter: PNGExporter instance.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, sc in enumerate(sc_images):
        frame = sc.pixel_array
        if frame.dtype != np.uint8:
            min_val, max_val = frame.min(), frame.max()
            if max_val > min_val:
                frame = ((frame - min_val) / (max_val - min_val) * 255.0).astype(
                    np.uint8
                )
            else:
                frame = frame.astype(np.uint8)
        from PIL import Image

        Image.fromarray(frame).save(output_dir / f"{idx:04d}.png")


def process_single_case(
    case_dir: Path, root_dir: Path, output_root: Path, class_num: int
):
    """
    Orchestrate full pipeline for one case.
    """
    case_id = case_dir.name.replace("case_", "")
    output_case_dir = output_root / f"class{class_num}" / case_dir.name
    output_case_dir.mkdir(parents=True, exist_ok=True)

    resampler = VolumeResampler()
    exporter = PNGExporter()

    # --- 1. Process T2 (Reference) ---
    t2_volume, t2_datasets = load_modality_volume(
        case_id, class_num, root_dir, "processed", "nbia", resampler
    )

    if not t2_volume:
        logger.warning(f"Skipping case {case_id}: Missing T2 data")
        return

    # Save T2 DICOM
    t2_arr = sitk.GetArrayFromImage(t2_volume)
    sc_t2_list = create_sc_image(t2_datasets, t2_arr, "Aligned T2", 101, modality="MR")
    save_sc_series(sc_t2_list, output_case_dir, "t2_aligned")

    # Export T2 PNG
    export_sc_series_to_png(sc_t2_list, output_case_dir / "t2", exporter)

    # --- 2. Process ADC ---
    adc_volume, adc_datasets = load_modality_volume(
        case_id, class_num, root_dir, "processed_ep2d_adc", "nbia_ep2d_adc", resampler
    )

    if adc_volume:
        # Resample to T2
        adc_resampled = resampler.resample_to_reference(adc_volume, t2_volume)
        adc_arr = sitk.GetArrayFromImage(adc_resampled)

        # Create DICOM (using T2 datasets as reference for geometry/frame of reference)
        # But we might want to keep some ADC metadata?
        # For 'Aligned' series, they share the Frame of Reference of T2.
        sc_adc_list = create_sc_image(
            t2_datasets, adc_arr, "Aligned ADC", 102, modality="MR"
        )
        save_sc_series(sc_adc_list, output_case_dir, "adc_aligned")

        # Export PNG
        export_sc_series_to_png(sc_adc_list, output_case_dir / "adc", exporter)
    else:
        logger.warning(f"Case {case_id}: Missing ADC")

    # --- 3. Process Calc ---
    calc_volume, calc_datasets = load_modality_volume(
        case_id, class_num, root_dir, "processed_ep2d_calc", "nbia_ep2d_calc", resampler
    )

    if calc_volume:
        # Resample to T2
        calc_resampled = resampler.resample_to_reference(calc_volume, t2_volume)
        calc_arr = sitk.GetArrayFromImage(calc_resampled)

        sc_calc_list = create_sc_image(
            t2_datasets, calc_arr, "Aligned Calc", 103, modality="MR"
        )
        save_sc_series(sc_calc_list, output_case_dir, "calc_aligned")

        export_sc_series_to_png(sc_calc_list, output_case_dir / "calc", exporter)
    else:
        logger.warning(f"Case {case_id}: Missing Calc")

    # --- 4. Handle Segments ---
    processed_seg_root = (
        root_dir / "processed_seg" / f"class{class_num}" / f"case_{case_id}"
    )
    if processed_seg_root.exists():
        # Iterate over series UIDs (usually just one that matches T2 or similar)
        # We look for subdirectories that contain mask folders
        # Structure: processed_seg/classX/case_Y/SERIES_UID/MASK_NAME/*.png

        # We need to find the series directory.
        # In the old logic, it matched T2 series UID or took the first one.
        seg_series_dirs = [d for d in processed_seg_root.iterdir() if d.is_dir()]

        if seg_series_dirs:
            # Try to find one matching T2
            target_seg_dir = None
            t2_uid = t2_datasets[0].SeriesInstanceUID

            for d in seg_series_dirs:
                if d.name == t2_uid:
                    target_seg_dir = d
                    break

            if not target_seg_dir:
                target_seg_dir = seg_series_dirs[0]  # Fallback

            # Get T2 dimensions for creating full-volume masks
            t2_num_slices = t2_arr.shape[0]
            t2_height, t2_width = t2_arr.shape[1], t2_arr.shape[2]

            # Iterate over masks (e.g., "prostate", "target1", "target2")
            for mask_name_dir in target_seg_dir.iterdir():
                if not mask_name_dir.is_dir():
                    continue

                mask_name = mask_name_dir.name

                try:
                    # Create full-volume mask array (all zeros initially)
                    full_mask = np.zeros(
                        (t2_num_slices, t2_height, t2_width), dtype=np.uint8
                    )

                    # Load individual mask slices and place them at correct indices
                    mask_files = sorted(mask_name_dir.glob("*.png"))
                    for mask_file in mask_files:
                        # Get slice index from filename (e.g., "0021.png" -> 21)
                        slice_idx = int(mask_file.stem)
                        if 0 <= slice_idx < t2_num_slices:
                            mask_slice = np.array(Image.open(mask_file).convert("L"))
                            # Resize if necessary
                            if mask_slice.shape != (t2_height, t2_width):
                                mask_slice = np.array(
                                    Image.fromarray(mask_slice).resize(
                                        (t2_width, t2_height), Image.NEAREST
                                    )
                                )
                            full_mask[slice_idx] = mask_slice

                    # Export mask PNGs directly (matching T2 slice numbering)
                    mask_output_dir = output_case_dir / f"mask_{mask_name}"
                    mask_output_dir.mkdir(parents=True, exist_ok=True)

                    for idx in range(t2_num_slices):
                        mask_slice = full_mask[idx]
                        Image.fromarray(mask_slice).save(
                            mask_output_dir / f"{idx:04d}.png"
                        )

                    logger.info(f"Exported mask {mask_name} for case {case_id}")

                except Exception as e:
                    logger.warning(
                        f"Failed to process mask {mask_name} for case {case_id}: {e}"
                    )


if __name__ == "__main__":
    cli()
