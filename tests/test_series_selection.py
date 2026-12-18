"""Loading one series as one volume from a directory that holds a whole study.

Vendor exports (syngo.via, Philips) can keep every series of a study in one
directory, add a non-image object to a series, and store several b-values in
one diffusion series.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk
from pydicom.uid import generate_uid

from dicom_mapper.io.dicom import retain_source_series
from dicom_mapper.processing.resampling import VolumeResampler

N = 3  # slices per volume


def _write(datasets, study_dir: Path, prefix: str) -> None:
    study_dir.mkdir(parents=True, exist_ok=True)
    for i, ds in enumerate(datasets):
        ds.save_as(study_dir / f"{prefix}{i:03d}", enforce_file_format=True)


def _series(synthetic_mr_series, value: int, b_value: float | None = None):
    """A 3-slice series whose every pixel is ``value``."""
    datasets = synthetic_mr_series(n=N)
    for ds in datasets:
        ds.PixelData = np.full((ds.Rows, ds.Columns), value, dtype=np.uint16).tobytes()
        if b_value is not None:
            ds.DiffusionBValue = b_value
    return datasets


def _load(study_dir: Path, **kwargs) -> np.ndarray:
    volume = VolumeResampler().load_dicom_series_as_sitk(study_dir, **kwargs)
    return sitk.GetArrayFromImage(volume)


def _multi_b(synthetic_mr_series, b_values=(50.0, 1000.0)):
    """One diffusion series holding a volume per b-value; pixel value = b."""
    uid = generate_uid()
    datasets = []
    for b in b_values:
        volume = _series(synthetic_mr_series, int(b), b_value=b)
        for ds in volume:
            ds.SeriesInstanceUID = uid
        datasets += volume
    return uid, datasets


def test_each_series_in_a_shared_directory_loads_its_own_pixels(
    synthetic_mr_series, tmp_path,
) -> None:
    t2 = _series(synthetic_mr_series, 100)
    adc = _series(synthetic_mr_series, 200)
    _write(t2, tmp_path, "a")
    _write(adc, tmp_path, "b")

    assert np.all(_load(tmp_path, series_uid=t2[0].SeriesInstanceUID) == 100)
    assert np.all(_load(tmp_path, series_uid=adc[0].SeriesInstanceUID) == 200)


def test_shared_directory_without_a_series_uid_is_rejected(
    synthetic_mr_series, tmp_path,
) -> None:
    _write(_series(synthetic_mr_series, 100), tmp_path, "a")
    _write(_series(synthetic_mr_series, 200), tmp_path, "b")

    with pytest.raises(ValueError, match="exactly one DICOM series"):
        _load(tmp_path)


def test_single_series_directory_needs_no_series_uid(
    synthetic_mr_series, tmp_path,
) -> None:
    _write(_series(synthetic_mr_series, 100), tmp_path, "a")

    assert _load(tmp_path).shape[0] == N


def test_unknown_series_uid_is_rejected(synthetic_mr_series, tmp_path) -> None:
    _write(_series(synthetic_mr_series, 100), tmp_path, "a")

    with pytest.raises(ValueError, match="not found"):
        _load(tmp_path, series_uid=generate_uid())


def test_non_image_object_in_a_series_is_left_out(
    synthetic_mr_series, tmp_path,
) -> None:
    t2 = _series(synthetic_mr_series, 100)
    raw = _series(synthetic_mr_series, 999)[0]  # stands in for Raw Data Storage
    raw.SeriesInstanceUID = t2[0].SeriesInstanceUID
    del raw.ImagePositionPatient
    _write(t2 + [raw], tmp_path, "a")

    volume = _load(tmp_path, series_uid=t2[0].SeriesInstanceUID)

    assert volume.shape[0] == N
    assert np.all(volume == 100)


def test_multi_b_series_loads_the_highest_b_value_when_asked(
    synthetic_mr_series, tmp_path,
) -> None:
    uid, datasets = _multi_b(synthetic_mr_series)
    _write(datasets, tmp_path, "d")

    volume = _load(tmp_path, series_uid=uid, highest_b=True)

    assert volume.shape[0] == N
    assert np.all(volume == 1000)


def test_multi_b_volume_keeps_the_series_geometry_whatever_the_file_order(
    synthetic_mr_series, tmp_path,
) -> None:
    uid, datasets = _multi_b(synthetic_mr_series)
    _write(datasets[::-1], tmp_path, "d")  # files descend along the slice normal

    volume = VolumeResampler().load_dicom_series_as_sitk(
        tmp_path, series_uid=uid, highest_b=True,
    )

    assert volume.GetOrigin() == (0.0, 0.0, 0.0)
    assert volume.GetSpacing()[2] == pytest.approx(3.0)


def test_multi_b_series_reads_siemens_private_b_values(
    synthetic_mr_series, tmp_path,
) -> None:
    uid, datasets = _multi_b(synthetic_mr_series)
    for ds in datasets:
        block = ds.private_block(0x0019, "SIEMENS MR HEADER", create=True)
        block.add_new(0x0C, "IS", int(ds.DiffusionBValue))
        del ds.DiffusionBValue
    _write(datasets, tmp_path, "d")

    assert np.all(_load(tmp_path, series_uid=uid, highest_b=True) == 1000)


def test_multi_b_series_is_rejected_unless_a_b_value_is_asked_for(
    synthetic_mr_series, tmp_path,
) -> None:
    uid, datasets = _multi_b(synthetic_mr_series)
    _write(datasets, tmp_path, "d")

    with pytest.raises(ValueError, match="not a single volume"):
        _load(tmp_path, series_uid=uid)


def test_repeated_positions_without_b_values_are_rejected(
    synthetic_mr_series, tmp_path,
) -> None:
    first = _series(synthetic_mr_series, 1)
    second = _series(synthetic_mr_series, 2)
    for ds in second:
        ds.SeriesInstanceUID = first[0].SeriesInstanceUID
    _write(first + second, tmp_path, "d")

    with pytest.raises(ValueError, match="have none"):
        _load(tmp_path, series_uid=first[0].SeriesInstanceUID, highest_b=True)


def test_retention_copies_only_the_requested_series(
    synthetic_mr_series, tmp_path,
) -> None:
    t2 = _series(synthetic_mr_series, 100)
    _write(t2, tmp_path / "study", "a")
    _write(_series(synthetic_mr_series, 200), tmp_path / "study", "b")

    retained = retain_source_series(
        tmp_path / "study", tmp_path / "t2_source",
        series_uid=t2[0].SeriesInstanceUID,
    )

    assert {ds.SOPInstanceUID for ds in retained} == {ds.SOPInstanceUID for ds in t2}
