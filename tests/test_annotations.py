"""Annotation ingest onto the reference (T2) grid, through ``load_case_masks``.

Fixtures are synthetic, hand-written 3D Slicer ``.seg.nrrd`` files
(``write_seg_nrrd`` in conftest).
"""

from __future__ import annotations

import functools

import numpy as np
import pytest
import SimpleITK as sitk

from dicom_mapper.io.annotations import load_case_masks, parse_segment_map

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


def test_unreadable_segmentation_is_an_error(tmp_path) -> None:
    (tmp_path / "broken.seg.nrrd").write_bytes(b"not an nrrd at all")

    with pytest.raises(ValueError, match=r"broken\.seg\.nrrd.*unreadable"):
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


@pytest.mark.parametrize("name", ["notes.txt", "prostate.nii.gz", "IM000001"])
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
