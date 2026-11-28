"""Unit tests for the DICOM-aware mesh rasterizer."""

from __future__ import annotations

import numpy as np
import pytest
import SimpleITK as sitk
import trimesh

from dicom_mapper.processing.mesh_rasterization import (
    rasterize_mesh_into_reference,
    reference_image_from_geometry,
)


def _box_mesh(center_xyz, extents=(10.0, 10.0, 10.0)) -> trimesh.Trimesh:
    box = trimesh.creation.box(extents=extents)
    box.apply_translation(center_xyz)
    return box


def _bbox_voxel_indices(volume: np.ndarray) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Return inclusive (z, y, x) bounding box of non-zero voxels in a (Nz, Ny, Nx) volume."""
    nz_idx = np.where(volume.any(axis=(1, 2)))[0]
    ny_idx = np.where(volume.any(axis=(0, 2)))[0]
    nx_idx = np.where(volume.any(axis=(0, 1)))[0]
    return (
        (int(nz_idx.min()), int(nz_idx.max())),
        (int(ny_idx.min()), int(ny_idx.max())),
        (int(nx_idx.min()), int(nx_idx.max())),
    )


def test_axis_aligned_box_rasterizes_at_expected_voxel_position():
    """A 10mm box at known patient-space position should land at the matching voxel range."""
    # Reference: 1mm in-plane, 3mm slice; origin offset from world origin so the test
    # exercises non-zero translation.
    ref = reference_image_from_geometry(
        origin=(40.0, 50.0, 60.0),
        spacing=(1.0, 1.0, 3.0),
        direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        size=(40, 40, 30),  # (Nx, Ny, Nz) in SITK convention
    )
    # Box spans physical x:[50,60], y:[60,70], z:[70,80].
    mesh = _box_mesh(center_xyz=(55.0, 65.0, 75.0), extents=(10.0, 10.0, 10.0))

    vol = rasterize_mesh_into_reference(mesh, ref)

    assert vol.shape == (30, 40, 40)  # (Nz, Ny, Nx)
    assert vol.dtype == np.uint8
    assert (vol == 255).any()

    (z_lo, z_hi), (y_lo, y_hi), (x_lo, x_hi) = _bbox_voxel_indices(vol > 0)
    # Expected voxel ranges given the geometry above:
    #   x: (50-40)/1 .. (60-40)/1 = [10, 20]
    #   y: (60-50)/1 .. (70-50)/1 = [10, 20]
    #   z: (70-60)/3 .. (80-60)/3 = [3.33, 6.67]
    # Allow ±1 voxel tolerance for boundary-cell partial inclusion.
    assert 9 <= x_lo <= 11 and 19 <= x_hi <= 21, f"x range {x_lo, x_hi}"
    assert 9 <= y_lo <= 11 and 19 <= y_hi <= 21, f"y range {y_lo, y_hi}"
    assert 2 <= z_lo <= 4 and 5 <= z_hi <= 7, f"z range {z_lo, z_hi}"


def test_negative_origin_mesh_is_cropped_not_shifted():
    """A mesh whose bounding box extends past the image origin must be cropped, not shifted."""
    ref = reference_image_from_geometry(
        origin=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
        direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        size=(20, 20, 20),
    )
    # Box centered at (-2, 5, 5) with extent 10 — spans physical x:[-7,3], y:[0,10], z:[0,10].
    # The portion with x < 0 is outside the reference and should NOT appear in the output.
    mesh = _box_mesh(center_xyz=(-2.0, 5.0, 5.0), extents=(10.0, 10.0, 10.0))

    vol = rasterize_mesh_into_reference(mesh, ref)
    assert (vol == 255).any()

    # Only x in [0, 3] should appear (the part inside the reference grid).
    nonzero_x = np.where(vol.any(axis=(0, 1)))[0]
    assert nonzero_x.min() == 0
    assert nonzero_x.max() <= 4, (
        f"mesh leaked past expected x=3 boundary into {nonzero_x.max()}; "
        "this is the negative-origin-shift bug we're fixing"
    )

    # And the y/z ranges should be undisturbed (no shift in the orthogonal axes).
    nonzero_y = np.where(vol.any(axis=(0, 2)))[0]
    nonzero_z = np.where(vol.any(axis=(1, 2)))[0]
    assert -1 <= nonzero_y.min() <= 1 and 9 <= nonzero_y.max() <= 11
    assert -1 <= nonzero_z.min() <= 1 and 9 <= nonzero_z.max() <= 11


def test_mesh_completely_outside_reference_returns_empty_volume():
    """A mesh whose bounding box does not intersect the reference grid returns all zeros."""
    ref = reference_image_from_geometry(
        origin=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
        direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        size=(20, 20, 20),
    )
    # Box centered at (1000, 1000, 1000) — way past the 20-voxel reference.
    mesh = _box_mesh(center_xyz=(1000.0, 1000.0, 1000.0), extents=(5.0, 5.0, 5.0))

    vol = rasterize_mesh_into_reference(mesh, ref)
    assert vol.shape == (20, 20, 20)
    assert vol.sum() == 0


def test_empty_mesh_returns_empty_volume():
    """An empty mesh returns an all-zero volume of the correct shape, no exception."""
    ref = reference_image_from_geometry(
        origin=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
        direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        size=(8, 8, 8),
    )
    empty = trimesh.Trimesh(vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.int64))
    vol = rasterize_mesh_into_reference(empty, ref)
    assert vol.shape == (8, 8, 8)
    assert vol.sum() == 0


def test_non_axial_direction_matrix_is_handled():
    """A reference with a non-identity direction matrix places the mesh at the rotated voxel position."""
    # 90-degree rotation around z. With this direction matrix:
    #   physical = direction @ (voxel * spacing) + origin
    # Pick origin (10, 10, 0), spacing (1, 1, 1). Physical (0, 20, 5) maps to voxel (10, 10, 5).
    rot_z_90 = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    ref = reference_image_from_geometry(
        origin=(10.0, 10.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
        direction=rot_z_90,
        size=(20, 20, 10),
    )
    mesh = _box_mesh(center_xyz=(0.0, 20.0, 5.0), extents=(4.0, 4.0, 4.0))

    vol = rasterize_mesh_into_reference(mesh, ref)
    assert vol.shape == (10, 20, 20)
    assert (vol == 255).any(), "rotated reference should still produce a non-empty rasterization"

    (z_lo, z_hi), (y_lo, y_hi), (x_lo, x_hi) = _bbox_voxel_indices(vol > 0)
    # Expected voxel coords: (8-12, 8-12, 3-7) — center (10, 10, 5) ± 2.
    assert 7 <= x_lo <= 9 and 11 <= x_hi <= 13, f"x range {x_lo, x_hi}"
    assert 7 <= y_lo <= 9 and 11 <= y_hi <= 13, f"y range {y_lo, y_hi}"
    assert 2 <= z_lo <= 4 and 6 <= z_hi <= 8, f"z range {z_lo, z_hi}"
