"""``process-vendor --annotations-dir``: Slicer ground truth for a vendor case.

The vendor zip is synthetic: a DICOMDIR file set holding one axial T2 series
(4 slices of 6x8 voxels, 0.5 x 0.5 x 3 mm, origin 0), zipped like a vendor
export.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner
from PIL import Image
from pydicom.fileset import FileSet

from dicom_mapper.cli.pipeline import cli

SHAPE = (4, 6, 8)  # numpy (Z, Y, X) of the synthetic T2
SPACING = (0.5, 0.5, 3.0)  # sitk (x, y, z)
CASE = "sample/case_vendor_a"


@pytest.fixture
def vendor_zips(tmp_path, synthetic_mr_series):
    """Factory: ``vendor_zips("vendor_a", ...)`` -> directory holding those zips."""

    def build(*stems: str) -> Path:
        input_dir = tmp_path / "zips"
        input_dir.mkdir()
        for stem in stems:
            datasets = synthetic_mr_series(
                n=SHAPE[0], rows=SHAPE[1], cols=SHAPE[2],
                sy=SPACING[1], sx=SPACING[0], sz=SPACING[2],
            )
            fs = FileSet()
            for ds in datasets:  # T2-weighted TSE, so classify_series picks it
                ds.ScanningSequence = "SE"
                ds.EchoTime = 100.0
                ds.RepetitionTime = 4000.0
                ds.StudyID = "1"  # DICOMDIR STUDY records need a StudyID
                fs.add(ds)
            fileset_dir = tmp_path / "filesets" / stem
            fs.write(fileset_dir)
            shutil.make_archive(str(input_dir / stem), "zip", fileset_dir)
        return input_dir

    return build


def _run(*args: str):
    return CliRunner().invoke(cli, ["process-vendor", *map(str, args)])


def _read_mask(case_dir: Path, channel: str) -> np.ndarray:
    files = sorted((case_dir / channel).glob("*.png"))
    return np.stack([np.array(Image.open(f)) for f in files])


def _prostate_and_lesion() -> tuple[np.ndarray, np.ndarray]:
    prostate = np.zeros(SHAPE, dtype=np.uint8)
    prostate[1:3, 1:5, 2:6] = 1
    lesion = np.zeros(SHAPE, dtype=np.uint8)
    lesion[2, 3, 4] = 1
    return prostate, lesion


def test_slicer_annotation_becomes_the_case_ground_truth(
    tmp_path, vendor_zips, write_seg_nrrd,
) -> None:
    input_dir = vendor_zips("vendor_a")
    prostate, lesion = _prostate_and_lesion()
    write_seg_nrrd(
        tmp_path / "ann" / "vendor_a" / "Segmentation.seg.nrrd",
        np.stack([prostate, lesion], axis=-1),
        [("Segment_1", 1, 0), ("Lesion", 1, 1)],
        spacing=SPACING,
    )
    out = tmp_path / "out"

    result = _run("--input-dir", input_dir, "--output-dir", out,
                  "--annotations-dir", tmp_path / "ann",
                  "--segment-map", "Segment_1=prostate")

    assert result.exit_code == 0, result.output
    case_dir = out / CASE
    n_t2 = len(list((case_dir / "t2").glob("*.png")))
    assert n_t2 == SHAPE[0]
    for channel, expected in (("mask_prostate", prostate), ("mask_target1", lesion)):
        assert sorted(p.name for p in (case_dir / channel).glob("*.png")) == sorted(
            p.name for p in (case_dir / "t2").glob("*.png")
        )
        np.testing.assert_array_equal(_read_mask(case_dir, channel), expected * 255)
    case_meta = json.loads((out / "metadata.json").read_text())["cases"][CASE]
    assert case_meta["slices_with_prostate"] == [1, 2]
    assert case_meta["slices_with_target"] == [2]


def test_without_annotations_masks_stay_zero(tmp_path, vendor_zips) -> None:
    out = tmp_path / "out"

    result = _run("--input-dir", vendor_zips("vendor_a"), "--output-dir", out)

    assert result.exit_code == 0, result.output
    for channel in ("mask_prostate", "mask_target1"):
        mask = _read_mask(out / CASE, channel)
        assert mask.shape == SHAPE and not mask.any()
    case_meta = json.loads((out / "metadata.json").read_text())["cases"][CASE]
    assert case_meta["slices_with_prostate"] == [] == case_meta["slices_with_target"]


def test_empty_annotation_subdirectory_means_annotated_negative(
    tmp_path, vendor_zips,
) -> None:
    (tmp_path / "ann" / "vendor_a").mkdir(parents=True)
    out = tmp_path / "out"

    result = _run("--input-dir", vendor_zips("vendor_a"), "--output-dir", out,
                  "--annotations-dir", tmp_path / "ann")

    assert result.exit_code == 0, result.output
    assert not _read_mask(out / CASE, "mask_prostate").any()


def test_every_zip_needs_its_annotation_subdirectory_before_any_processing(
    tmp_path, vendor_zips,
) -> None:
    input_dir = vendor_zips("vendor_a", "vendor_b")
    (tmp_path / "ann" / "vendor_a").mkdir(parents=True)  # vendor_b has none
    out = tmp_path / "out"

    result = _run("--input-dir", input_dir, "--output-dir", out,
                  "--annotations-dir", tmp_path / "ann")

    assert result.exit_code == 2
    assert "vendor_b" in result.output
    assert not (out / "sample").exists()


def test_segment_map_requires_annotations_dir(tmp_path, vendor_zips) -> None:
    result = _run("--input-dir", vendor_zips("vendor_a"), "--output-dir", tmp_path / "out",
                  "--segment-map", "Segment_1=prostate")

    assert result.exit_code == 2
    assert "--annotations-dir" in result.output


def test_malformed_segment_map_is_a_usage_error(tmp_path, vendor_zips) -> None:
    (tmp_path / "ann" / "vendor_a").mkdir(parents=True)

    result = _run("--input-dir", vendor_zips("vendor_a"), "--output-dir", tmp_path / "out",
                  "--annotations-dir", tmp_path / "ann", "--segment-map", "Segment_1=gland")

    assert result.exit_code == 2
    assert "Segment_1=gland" in result.output


def test_broken_annotation_fails_before_any_case_output(
    tmp_path, vendor_zips, write_seg_nrrd,
) -> None:
    prostate, _ = _prostate_and_lesion()
    write_seg_nrrd(tmp_path / "ann" / "vendor_a" / "s.seg.nrrd", prostate,
                   [("Segment_1", 1, 0)], spacing=SPACING)  # unmapped name
    out = tmp_path / "out"

    result = _run("--input-dir", vendor_zips("vendor_a"), "--output-dir", out,
                  "--annotations-dir", tmp_path / "ann")

    assert isinstance(result.exception, ValueError)
    assert "Segment_1" in str(result.exception)
    assert not (out / CASE).exists()
