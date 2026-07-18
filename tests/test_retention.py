"""Tests for opt-in source-series retention (DM-1)."""

from __future__ import annotations

from pathlib import Path

from dicom_mapper.io.dicom import load_dicom_series, retain_source_series


def _write_series(datasets, out_dir: Path, *, names) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ds, name in zip(datasets, names):
        ds.save_as(out_dir / name, enforce_file_format=True)


def test_retain_source_series_preserves_count_and_z_order(
    synthetic_mr_series, tmp_path,
) -> None:
    datasets = synthetic_mr_series(n=4, rows=8, cols=8, sz=3.0)
    src = tmp_path / "src"
    # Write files in a deliberately non-z filename order to prove reload sorts.
    _write_series(
        datasets, src,
        names=["c.dcm", "a.dcm", "d.dcm", "b.dcm"],
    )

    dest = tmp_path / "case" / "t2_source"
    retained = retain_source_series(src, dest)

    # Count preserved.
    assert len(retained) == 4
    assert len(list(dest.glob("*.dcm"))) == 4

    # z-order matches what load_dicom_series produces on the destination.
    reloaded = load_dicom_series(dest)
    assert [d.SOPInstanceUID for d in retained] == [
        d.SOPInstanceUID for d in reloaded
    ]
    zs = [float(d.ImagePositionPatient[2]) for d in retained]
    assert zs == sorted(zs)


def test_retain_adds_dcm_suffix_when_missing(synthetic_mr_series, tmp_path) -> None:
    datasets = synthetic_mr_series(n=2, rows=8, cols=8)
    src = tmp_path / "src"
    _write_series(datasets, src, names=["slice0", "slice1"])  # no .dcm suffix

    dest = tmp_path / "t2_source"
    retained = retain_source_series(src, dest)

    assert len(retained) == 2
    assert sorted(p.name for p in dest.glob("*.dcm")) == ["slice0.dcm", "slice1.dcm"]
