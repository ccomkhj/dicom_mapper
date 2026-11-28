"""Vendor series classification: the T2 reference must be axial and non-diffusion."""

from __future__ import annotations

import logging

import pytest
from pydicom.fileset import FileSet

from dicom_mapper.io.vendor import classify_series, get_series_info, series_plane

AXIAL = [1, 0, 0, 0, 1, 0]
SAGITTAL = [0, 1, 0, 0, 0, -1]
CORONAL = [1, 0, 0, 0, 0, -1]
# Oblique-axial prostate scan, tilted ~19 degrees about the x axis.
OBLIQUE_AXIAL = [1.0, -0.01, 0.01, 0.01, 0.95, -0.32]


def _series(number, *, plane="axial", size=512, te=105.0, tr=4000.0, seq="SE",
            image_type=("ORIGINAL", "PRIMARY", "M"), b_value=None) -> dict:
    """One ``get_series_info`` record; defaults describe a T2-weighted TSE."""
    return {
        "uid": f"1.2.{number}",
        "num_images": 24,
        "series_number": number,
        "rows": size,
        "columns": size,
        "image_type": list(image_type),
        "scanning_sequence": seq,
        "echo_time": te,
        "repetition_time": tr,
        "dicom_dir": f"/data/{number}",
        "plane": plane,
        "b_value": b_value,
    }


# --- series_plane ----------------------------------------------------------


@pytest.mark.parametrize(
    "iop, expected",
    [
        (AXIAL, "axial"),
        (SAGITTAL, "sagittal"),
        (CORONAL, "coronal"),
        (OBLIQUE_AXIAL, "axial"),
    ],
)
def test_series_plane_is_dominant_axis_of_slice_normal(iop, expected) -> None:
    assert series_plane(iop) == expected


@pytest.mark.parametrize("iop", [None, []])
def test_series_plane_is_none_without_orientation(iop) -> None:
    assert series_plane(iop) is None


def test_series_plane_rejects_malformed_orientation() -> None:
    with pytest.raises(ValueError, match="6 values"):
        series_plane([1, 0, 0])


# --- classify_series: the three real failure shapes ------------------------


def test_axial_t2_beats_sagittal_closer_to_512() -> None:
    # Philips Achieva / Elition X: sagittal 512² vs axial 672².
    series = [_series(201, plane="sagittal", size=512), _series(301, size=672)]

    assert classify_series(series)["t2"]["series_number"] == 301


def test_axial_t2_wins_equal_size_tie_with_sagittal_listed_first() -> None:
    # Siemens Prisma: sagittal, axial and coronal T2 all 704², sagittal first.
    series = [
        _series(3, plane="sagittal", size=704),
        _series(4, plane="axial", size=704),
        _series(5, plane="coronal", size=704),
    ]

    assert classify_series(series)["t2"]["series_number"] == 4


def test_axial_high_b_dwi_with_long_te_is_not_a_t2_candidate() -> None:
    # Elition X: b1400 DWI is axial spin-echo with TE 81 and long TR; sized so
    # it would beat the true T2 on the closest-to-512² rule.
    series = [
        _series(402, size=480, te=81.0, b_value=1400.0),
        _series(301, size=1024, b_value=0.0),
    ]

    assert classify_series(series)["t2"]["series_number"] == 301


# --- classify_series: contract edges ---------------------------------------


def test_closest_to_512_breaks_ties_among_axial_candidates() -> None:
    series = [_series(1, size=1024), _series(2, size=480), _series(3, size=320)]

    assert classify_series(series)["t2"]["series_number"] == 2


def test_series_without_orientation_is_never_a_t2_candidate() -> None:
    assert classify_series([_series(1, plane=None)])["t2"] is None


def test_no_axial_t2_yields_none_and_logs_skipped_planes(caplog) -> None:
    series = [_series(3, plane="sagittal"), _series(5, plane="coronal")]

    with caplog.at_level(logging.WARNING, logger="dicom_mapper.io.vendor"):
        result = classify_series(series)

    assert result["t2"] is None
    assert "axial" in caplog.text
    assert "sagittal" in caplog.text and "coronal" in caplog.text


def test_adc_and_calc_classification_is_unaffected_by_plane_rule() -> None:
    series = [
        _series(4),
        _series(9, plane="sagittal", seq="['GR', 'EP']", te=73.0,
                image_type=("DERIVED", "PRIMARY", "DIFFUSION", "ADC")),
        _series(11, plane=None, seq="['GR', 'EP']", te=75.0, b_value=1400.0,
                image_type=("DERIVED", "PRIMARY", "DIFFUSION", "TRACEW")),
    ]

    result = classify_series(series)

    assert result["t2"]["series_number"] == 4
    assert result["adc"]["series_number"] == 9
    assert result["calc"]["series_number"] == 11


# --- get_series_info: plane and b-value come from the first DICOM ----------


def test_get_series_info_reports_plane_and_b_value(tmp_path, synthetic_mr_series) -> None:
    sagittal_t2 = synthetic_mr_series(n=2)
    axial_dwi = synthetic_mr_series(n=2)
    for ds in sagittal_t2:
        ds.SeriesNumber = 3
        ds.ImageOrientationPatient = SAGITTAL
    for ds in axial_dwi:
        ds.SeriesNumber = 7
        ds.DiffusionBValue = 1400
    fs = FileSet()
    for ds in sagittal_t2 + axial_dwi:
        ds.StudyID = "1"  # DICOMDIR STUDY records require a non-empty StudyID
        fs.add(ds)
    fs.write(tmp_path)

    info = {s["series_number"]: s for s in get_series_info(tmp_path / "DICOMDIR")}

    assert (info[3]["plane"], info[3]["b_value"]) == ("sagittal", None)
    assert (info[7]["plane"], info[7]["b_value"]) == ("axial", 1400.0)
