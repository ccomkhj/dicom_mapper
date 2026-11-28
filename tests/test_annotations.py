"""Annotation ingest onto the reference (T2) grid, through ``load_case_masks``.

Fixtures are synthetic: hand-written 3D Slicer ``.seg.nrrd`` files
(``write_seg_nrrd`` in conftest), NIfTI/NRRD labelmaps written by SimpleITK, and
DICOM SEG objects built by this repo's own ``create_multisegment_segmentation``
on a synthetic MR series that lies on the reference grid.
"""

from __future__ import annotations

import functools
from pathlib import Path

import highdicom as hd
import numpy as np
import pytest
import SimpleITK as sitk

from dicom_mapper.core.highdicom_creation import (
    SegmentDefinition,
    create_multisegment_segmentation,
)
from dicom_mapper.io.annotations import load_case_masks, parse_segment_map
from dicom_mapper.processing.resampling import VolumeResampler

SPACING = (0.5, 0.5, 3.0)  # sitk (x, y, z)
ORIGIN = (10.0, 20.0, 30.0)  # LPS
SHAPE = (4, 6, 8)  # numpy (Z, Y, X)


def _reference() -> sitk.Image:
    image = sitk.Image(SHAPE[2], SHAPE[1], SHAPE[0], sitk.sitkFloat32)
    image.SetSpacing(SPACING)
    image.SetOrigin(ORIGIN)
    return image


@pytest.fixture
def write(write_seg_nrrd):
    """``write_seg_nrrd`` defaulting to the reference grid."""
    return functools.partial(write_seg_nrrd, spacing=SPACING, origin=ORIGIN)


@pytest.fixture
def source_series(synthetic_mr_series):
    """Synthetic single-frame MR datasets lying exactly on the reference grid."""
    datasets = synthetic_mr_series(
        n=SHAPE[0], rows=SHAPE[1], cols=SHAPE[2],
        sy=SPACING[1], sx=SPACING[0], sz=SPACING[2],
    )
    for i, ds in enumerate(datasets):
        ds.ImagePositionPatient = [ORIGIN[0], ORIGIN[1], ORIGIN[2] + i * SPACING[2]]
    return datasets


_CODE = ("T-D0050", "SRT", "Tissue")  # coded concepts are irrelevant to ingest


def _write_dicom_seg(path: Path, datasets, labelmap: np.ndarray, labels: list[str]) -> None:
    """Write a BINARY DICOM SEG; segment ``i`` (1-based) is ``labelmap == i``."""
    seg = create_multisegment_segmentation(
        datasets, labelmap,
        segments=[SegmentDefinition(i, label, _CODE, _CODE)
                  for i, label in enumerate(labels, start=1)],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    seg.save_as(path)


def _write_labelmap(path: Path, array: np.ndarray) -> None:
    """Write a plain labelmap on the reference grid (format from the suffix)."""
    image = sitk.GetImageFromArray(array.astype(np.uint8))
    image.CopyInformation(_reference())
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))


def _prostate_and_lesion() -> tuple[np.ndarray, np.ndarray]:
    prostate = np.zeros(SHAPE, dtype=np.uint8)
    prostate[1:3, 1:5, 2:6] = 1
    lesion = np.zeros(SHAPE, dtype=np.uint8)
    lesion[2, 3, 4] = 1
    return prostate, lesion


# --- reading and placing segments -----------------------------------------


def test_single_layer_segmentation_maps_names_to_masks(tmp_path, write) -> None:
    prostate, lesion = _prostate_and_lesion()
    labelmap = prostate.copy()
    labelmap[lesion > 0] = 2  # non-overlapping segments share one layer
    write(tmp_path / "Segmentation.seg.nrrd", labelmap,
          [("Prostate", 1, 0), ("Lesion 1", 2, 0)])

    masks = load_case_masks(tmp_path, _reference())

    assert set(masks) == {"mask_prostate", "mask_target1"}
    for mask in masks.values():
        assert mask.dtype == np.uint8 and mask.shape == SHAPE
    np.testing.assert_array_equal(masks["mask_prostate"], prostate - lesion)
    np.testing.assert_array_equal(masks["mask_target1"], lesion)


def test_multi_layer_segmentation_keeps_overlapping_segments(tmp_path, write) -> None:
    prostate, lesion = _prostate_and_lesion()  # lesion lies inside the prostate
    write(tmp_path / "Segmentation.seg.nrrd", np.stack([prostate, lesion], axis=-1),
          [("Prostate", 1, 0), ("Target1", 1, 1)])

    masks = load_case_masks(tmp_path, _reference())

    np.testing.assert_array_equal(masks["mask_prostate"], prostate)
    np.testing.assert_array_equal(masks["mask_target1"], lesion)


def test_segmentation_in_ras_space_lands_on_the_same_voxels(tmp_path, write) -> None:
    prostate, _ = _prostate_and_lesion()
    write(tmp_path / "a.seg.nrrd", prostate, [("Prostate", 1, 0)],
          space="right-anterior-superior")

    masks = load_case_masks(tmp_path, _reference())

    np.testing.assert_array_equal(masks["mask_prostate"], prostate)


def test_segmentation_on_a_cropped_coarser_grid_is_placed_by_position(
    tmp_path, write,
) -> None:
    # 2x coarser in-plane, cropped so its first voxel centre sits between
    # reference voxels 2 and 3 in x and y, on reference slice 1.
    coarse = np.zeros((2, 2, 2), dtype=np.uint8)
    coarse[0, 0, 0] = 1
    origin = (
        ORIGIN[0] + 2.5 * SPACING[0], ORIGIN[1] + 2.5 * SPACING[1], ORIGIN[2] + SPACING[2],
    )
    write(tmp_path / "a.seg.nrrd", coarse, [("Prostate", 1, 0)],
          spacing=(1.0, 1.0, 3.0), origin=origin)

    masks = load_case_masks(tmp_path, _reference())

    expected = np.zeros(SHAPE, dtype=np.uint8)
    expected[1, 2:4, 2:4] = 1  # one coarse voxel covers 2x2 reference voxels
    np.testing.assert_array_equal(masks["mask_prostate"], expected)


def test_lesion_rule_wins_and_all_lesions_merge_across_files(tmp_path, write) -> None:
    prostate, lesion = _prostate_and_lesion()
    second = np.zeros(SHAPE, dtype=np.uint8)
    second[1, 1, 2] = 1
    third = np.zeros(SHAPE, dtype=np.uint8)
    third[3, 5, 7] = 1
    labelmap = prostate.copy()
    labelmap[lesion > 0] = 2
    labelmap[second > 0] = 3
    write(tmp_path / "a.seg.nrrd", labelmap, [
        ("Gland", 1, 0),
        ("Prostate lesion 1", 2, 0),  # lesion rule is checked first
        ("Tumor 2", 3, 0),
    ])
    write(tmp_path / "b.seg.nrrd", third, [("Tumour 3", 1, 0)])

    masks = load_case_masks(tmp_path, _reference())

    np.testing.assert_array_equal(masks["mask_prostate"], prostate - lesion - second)
    np.testing.assert_array_equal(masks["mask_target1"], lesion | second | third)


def test_segment_map_overrides_names_and_can_ignore_segments(tmp_path, write) -> None:
    prostate, lesion = _prostate_and_lesion()
    labelmap = prostate.copy()
    labelmap[lesion > 0] = 2
    labelmap[0, 0, 0] = 3
    write(tmp_path / "s.seg.nrrd", labelmap,
          [("Segment_1", 1, 0), ("Segment_2", 2, 0), ("Urethra", 3, 0)])

    masks = load_case_masks(
        tmp_path, _reference(),
        segment_map={"Segment_1": "prostate", "Segment_2": "target", "Urethra": "ignore"},
    )

    np.testing.assert_array_equal(masks["mask_prostate"], prostate - lesion)
    np.testing.assert_array_equal(masks["mask_target1"], lesion)


def test_plain_labelmaps_are_named_by_file_stem(tmp_path) -> None:
    prostate, lesion = _prostate_and_lesion()
    second = np.zeros(SHAPE, dtype=np.uint8)
    second[3, 5, 7] = 1
    _write_labelmap(tmp_path / "prostate.nii.gz", prostate)
    _write_labelmap(tmp_path / "Lesion 1.nii", lesion * 7)  # any one non-zero label
    _write_labelmap(tmp_path / "target2.nrrd", second)

    masks = load_case_masks(tmp_path, _reference())

    np.testing.assert_array_equal(masks["mask_prostate"], prostate)
    np.testing.assert_array_equal(masks["mask_target1"], lesion | second)


def test_dicom_seg_round_trips_onto_its_source_series(tmp_path, source_series) -> None:
    (tmp_path / "t2").mkdir()
    for i, ds in enumerate(source_series):
        ds.save_as(tmp_path / "t2" / f"{i:04d}.dcm", enforce_file_format=True)
    reference = VolumeResampler().load_dicom_series_as_sitk(tmp_path / "t2")
    prostate, lesion = _prostate_and_lesion()
    labelmap = prostate.copy()
    labelmap[lesion > 0] = 2
    # Vendor exports carry no file suffix: the SOP class identifies a SEG.
    _write_dicom_seg(tmp_path / "annotations" / "IM000001", source_series, labelmap,
                     ["Prostate gland", "Lesion"])

    masks = load_case_masks(tmp_path / "annotations", reference)

    np.testing.assert_array_equal(masks["mask_prostate"], prostate - lesion)
    np.testing.assert_array_equal(masks["mask_target1"], lesion)


def test_formats_mixed_in_one_directory_merge_per_mask(
    tmp_path, write, source_series,
) -> None:
    prostate, lesion = _prostate_and_lesion()
    second = np.zeros(SHAPE, dtype=np.uint8)
    second[3, 5, 7] = 1
    write(tmp_path / "Segmentation.seg.nrrd", prostate, [("Prostate", 1, 0)])
    _write_labelmap(tmp_path / "lesion1.nii.gz", lesion)
    _write_dicom_seg(tmp_path / "syngo" / "IM000001", source_series, second, ["Lesion 2"])

    masks = load_case_masks(tmp_path, _reference())

    np.testing.assert_array_equal(masks["mask_prostate"], prostate)
    np.testing.assert_array_equal(masks["mask_target1"], lesion | second)


def test_files_are_found_recursively_and_dotfiles_are_skipped(tmp_path, write) -> None:
    prostate, _ = _prostate_and_lesion()
    write(tmp_path / "export" / "nested" / "a.seg.nrrd", prostate, [("Prostate", 1, 0)])
    (tmp_path / ".DS_Store").write_bytes(b"\x00")
    (tmp_path / "export" / "._a.seg.nrrd").write_bytes(b"AppleDouble junk")

    masks = load_case_masks(tmp_path, _reference())

    np.testing.assert_array_equal(masks["mask_prostate"], prostate)


def test_empty_annotation_directory_means_nothing_found(tmp_path) -> None:
    masks = load_case_masks(tmp_path, _reference())

    assert masks["mask_prostate"].shape == SHAPE
    assert not masks["mask_prostate"].any() and not masks["mask_target1"].any()


# --- contract errors -------------------------------------------------------


def test_unknown_segment_name_is_an_error_naming_file_and_segment(tmp_path, write) -> None:
    prostate, _ = _prostate_and_lesion()
    write(tmp_path / "s.seg.nrrd", prostate, [("Segment_1", 1, 0)])

    with pytest.raises(ValueError, match=r"s\.seg\.nrrd.*'Segment_1'"):
        load_case_masks(tmp_path, _reference())


def test_segment_outside_the_reference_volume_is_an_error(tmp_path, write) -> None:
    prostate, _ = _prostate_and_lesion()
    far_away = (ORIGIN[0] + 500.0, ORIGIN[1], ORIGIN[2])
    write(tmp_path / "s.seg.nrrd", prostate, [("Prostate", 1, 0)], origin=far_away)

    with pytest.raises(ValueError, match=r"s\.seg\.nrrd.*'Prostate'.*does not overlap"):
        load_case_masks(tmp_path, _reference())


@pytest.mark.parametrize("name", ["broken.seg.nrrd", "broken.nii.gz", "broken.nrrd"])
def test_unreadable_annotation_volume_is_an_error(tmp_path, name) -> None:
    (tmp_path / name).write_bytes(b"not an image at all")

    with pytest.raises(ValueError, match=rf"{name}.*unreadable"):
        load_case_masks(tmp_path, _reference())


def test_seg_nrrd_without_slicer_segment_fields_is_an_error(tmp_path, write) -> None:
    prostate, _ = _prostate_and_lesion()
    write(tmp_path / "plain.seg.nrrd", prostate, [])

    with pytest.raises(ValueError, match=r"plain\.seg\.nrrd.*no Slicer segment"):
        load_case_masks(tmp_path, _reference())


def test_slicer_segment_without_label_value_is_an_error(tmp_path, write) -> None:
    prostate, _ = _prostate_and_lesion()
    write(tmp_path / "old.seg.nrrd", prostate, [("Prostate", 1, 0)],
          omit_fields=("Segment0_LabelValue",))

    with pytest.raises(ValueError, match=r"old\.seg\.nrrd.*'Prostate'.*Segment0_LabelValue"):
        load_case_masks(tmp_path, _reference())


def test_plain_labelmap_with_several_labels_is_an_error(tmp_path) -> None:
    prostate, lesion = _prostate_and_lesion()
    labelmap = prostate.copy()
    labelmap[lesion > 0] = 2
    _write_labelmap(tmp_path / "prostate.nii.gz", labelmap)

    with pytest.raises(
        ValueError, match=r"prostate\.nii\.gz.*labels \[1, 2\].*one file per structure",
    ):
        load_case_masks(tmp_path, _reference())


def test_plain_nrrd_carrying_slicer_segment_fields_is_an_error(tmp_path, write) -> None:
    prostate, _ = _prostate_and_lesion()
    write(tmp_path / "Segmentation.nrrd", prostate, [("Lesion", 1, 0)])

    with pytest.raises(ValueError, match=r"Segmentation\.nrrd.*Slicer segment fields.*rename"):
        load_case_masks(tmp_path, _reference())


def test_fractional_dicom_seg_is_an_error(tmp_path, source_series) -> None:
    description = hd.seg.SegmentDescription(
        segment_number=1, segment_label="Prostate",
        segmented_property_category=hd.sr.CodedConcept(*_CODE),
        segmented_property_type=hd.sr.CodedConcept(*_CODE),
        algorithm_type=hd.seg.SegmentAlgorithmTypeValues.MANUAL,
    )
    hd.seg.Segmentation(
        source_images=source_series,
        pixel_array=np.full(SHAPE, 0.5, dtype=np.float32),
        segmentation_type=hd.seg.SegmentationTypeValues.FRACTIONAL,
        segment_descriptions=[description],
        series_instance_uid=hd.UID(), series_number=1,
        sop_instance_uid=hd.UID(), instance_number=1,
        manufacturer="test", manufacturer_model_name="test",
        software_versions="1", device_serial_number="1",
    ).save_as(tmp_path / "IM000001")

    with pytest.raises(ValueError, match=r"IM000001.*FRACTIONAL"):
        load_case_masks(tmp_path, _reference())


def test_non_segmentation_dicom_is_an_error(tmp_path, source_series) -> None:
    source_series[0].save_as(tmp_path / "IM000002", enforce_file_format=True)

    with pytest.raises(ValueError, match=r"IM000002.*not a Segmentation"):
        load_case_masks(tmp_path, _reference())


def test_malformed_dicom_seg_is_an_error_naming_the_file(tmp_path, source_series) -> None:
    # Right SOP class, but an MR image's content: not a decodable SEG.
    broken = source_series[0]
    broken.SOPClassUID = hd.UID("1.2.840.10008.5.1.4.1.1.66.4")  # Segmentation Storage
    broken.file_meta.MediaStorageSOPClassUID = broken.SOPClassUID
    broken.save_as(tmp_path / "IM000003", enforce_file_format=True)

    with pytest.raises(ValueError, match=r"IM000003.*unreadable DICOM SEG"):
        load_case_masks(tmp_path, _reference())


# IM000001: an extensionless file that is not DICOM either.
@pytest.mark.parametrize("name", ["notes.txt", "contours.stl", "IM000001"])
def test_unsupported_file_is_an_error(tmp_path, name) -> None:
    (tmp_path / name).write_bytes(b"lesion in left PZ")

    with pytest.raises(ValueError, match=rf"{name}.*unsupported annotation file"):
        load_case_masks(tmp_path, _reference())


def test_missing_annotation_directory_is_an_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="absent"):
        load_case_masks(tmp_path / "absent", _reference())


def test_bad_segment_map_value_is_an_error(tmp_path) -> None:
    with pytest.raises(ValueError, match="'gland'"):
        load_case_masks(tmp_path, _reference(), segment_map={"Segment_1": "gland"})


# --- segment map parsing ---------------------------------------------------


def test_parse_segment_map() -> None:
    assert parse_segment_map("Segment_1=prostate, Lesion A=target,Urethra=ignore") == {
        "Segment_1": "prostate", "Lesion A": "target", "Urethra": "ignore",
    }


@pytest.mark.parametrize(
    "text", ["", "Segment_1", "Segment_1=gland", "=prostate", "A=prostate,A=target"],
)
def test_parse_segment_map_rejects_malformed_text(text) -> None:
    with pytest.raises(ValueError, match="segment map"):
        parse_segment_map(text)
