"""Voxel-spacing persistence from a retained t2_source/ series (DM-1 follow-up)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_MOD_PATH = Path(__file__).resolve().parents[1] / "tools" / "generate_training_metadata.py"
_spec = importlib.util.spec_from_file_location("generate_training_metadata", _MOD_PATH)
generate_training_metadata = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(generate_training_metadata)


def _write_series(datasets, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, ds in enumerate(datasets):
        ds.save_as(out_dir / f"{i:04d}.dcm", enforce_file_format=True)


def test_reads_zyx_spacing_from_retained_t2_source(synthetic_mr_series, tmp_path) -> None:
    case_dir = tmp_path / "case_a"
    datasets = synthetic_mr_series(n=3, rows=8, cols=8, sy=0.6, sx=0.5, sz=3.0)
    _write_series(datasets, case_dir / "t2_source")

    spacing = generate_training_metadata.read_voxel_spacing_mm(case_dir)

    # (z, y, x) = (SliceThickness, PixelSpacing[0]=row/y, PixelSpacing[1]=col/x)
    assert spacing == [3.0, 0.6, 0.5]


def test_returns_none_without_t2_source(tmp_path) -> None:
    case_dir = tmp_path / "case_b"
    (case_dir / "t2").mkdir(parents=True)  # aligned PNGs only, no source series

    assert generate_training_metadata.read_voxel_spacing_mm(case_dir) is None
