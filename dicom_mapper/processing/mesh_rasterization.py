"""DICOM-aware rasterization of STL meshes into a reference image grid.

Given an STL mesh in patient-LPS coordinates and a SimpleITK reference image
that defines the target voxel grid (origin, spacing, direction, size), produce
a binary 3D ``(Nz, Ny, Nx)`` numpy array where True voxels are *inside* the mesh
in reference-image voxel coordinates.

This replaces the original mesh-local-coordinates rasterizer in
``tools/preprocessing/process_overlay_to_masks.py`` whose output was indexed by
mesh-bounding-box-relative slices and silently misaligned with the T2 grid by
whatever offset the mesh's bounding box happened to have in patient space.

The function is pure-numpy + trimesh + SimpleITK; no I/O.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import SimpleITK as sitk
import trimesh


def rasterize_mesh_into_reference(
    mesh: trimesh.Trimesh,
    reference: sitk.Image,
) -> np.ndarray:
    """Rasterize a mesh into the voxel grid of ``reference``.

    Args:
        mesh: A trimesh in physical (patient LPS, mm) coordinates.
        reference: A SimpleITK image whose origin, spacing, direction, and size
            define the target voxel grid.

    Returns:
        A ``(Nz, Ny, Nx)`` ``np.uint8`` array (matching ``sitk.GetArrayFromImage``
        ordering) where ``255`` means "inside the mesh" and ``0`` means "outside".
        Empty if the mesh is degenerate or its bounding box does not intersect
        the reference grid.
    """
    nx, ny, nz = reference.GetSize()
    if mesh.vertices.size == 0 or len(mesh.faces) == 0:
        return np.zeros((nz, ny, nx), dtype=np.uint8)

    voxel_mesh = _transform_mesh_to_reference_voxel_space(mesh, reference)
    voxel_grid, grid_origin = _voxelize_filled(voxel_mesh)
    if voxel_grid.size == 0:
        return np.zeros((nz, ny, nx), dtype=np.uint8)

    return _compose_into_reference_volume(
        voxel_grid=voxel_grid,
        grid_origin=grid_origin,
        reference_size=(nx, ny, nz),
    )


def _transform_mesh_to_reference_voxel_space(
    mesh: trimesh.Trimesh,
    reference: sitk.Image,
) -> trimesh.Trimesh:
    """Map mesh vertices from patient-physical space into reference-voxel space.

    Equivalent to looping ``reference.TransformPhysicalPointToContinuousIndex``
    over each vertex but vectorised: the transform is the affine
    ``idx = D⁻¹ · ((p − origin) / spacing)`` where ``D`` is the SITK direction
    matrix and division is component-wise. For a 1773-vertex mesh this is one
    matrix multiplication instead of 1773 SITK round-trips.
    """
    origin = np.array(reference.GetOrigin(), dtype=np.float64)
    spacing = np.array(reference.GetSpacing(), dtype=np.float64)
    direction_inv = np.linalg.inv(np.array(reference.GetDirection(), dtype=np.float64).reshape(3, 3))
    voxel_verts = (mesh.vertices - origin) @ direction_inv.T / spacing
    transformed = mesh.copy()
    transformed.vertices = voxel_verts
    return transformed


def _voxelize_filled(voxel_mesh: trimesh.Trimesh) -> Tuple[np.ndarray, np.ndarray]:
    """Voxelize a mesh that is already in voxel coordinates.

    Returns ``(voxel_grid, grid_origin)`` where ``voxel_grid`` is a ``(Nx, Ny, Nz)``
    bool array of solid voxels and ``grid_origin`` is the reference-voxel-space
    coordinate of ``voxel_grid[0, 0, 0]``. The mesh is expected to be a closed
    surface; ``.fill()`` produces solid interior voxels.
    """
    voxelized = voxel_mesh.voxelized(pitch=1.0)
    matrix = voxelized.matrix
    if matrix.size == 0:
        return np.zeros((0, 0, 0), dtype=bool), np.zeros(3, dtype=np.float64)
    filled = voxelized.fill()
    return filled.matrix.astype(bool), filled.transform[:3, 3].astype(np.float64)


def _compose_into_reference_volume(
    voxel_grid: np.ndarray,
    grid_origin: np.ndarray,
    reference_size: Tuple[int, int, int],
) -> np.ndarray:
    """Place a (Nx, Ny, Nz) voxel grid into a reference-shaped (Nz, Ny, Nx) volume.

    Handles the case where ``grid_origin`` extends to negative voxel indices by
    cropping the source grid by the negative offset rather than clipping the
    destination index — the bug in the previous implementation.
    """
    nx_ref, ny_ref, nz_ref = reference_size
    out = np.zeros((nz_ref, ny_ref, nx_ref), dtype=np.uint8)

    grid_shape = np.array(voxel_grid.shape, dtype=np.int64)  # (Nx_src, Ny_src, Nz_src)
    ref_shape = np.array([nx_ref, ny_ref, nz_ref], dtype=np.int64)
    floor_origin = np.floor(grid_origin).astype(np.int64)

    src_start = np.maximum(0, -floor_origin)
    dst_start = np.maximum(0, floor_origin)

    avail_src = grid_shape - src_start
    avail_dst = ref_shape - dst_start
    extent = np.minimum(avail_src, avail_dst)

    if not (extent > 0).all():
        return out

    sx0, sy0, sz0 = src_start
    dx0, dy0, dz0 = dst_start
    ex, ey, ez = extent

    # voxel_grid is (Nx, Ny, Nz); out is (Nz, Ny, Nx). Transpose source to (Nz, Ny, Nx).
    sub = voxel_grid[sx0 : sx0 + ex, sy0 : sy0 + ey, sz0 : sz0 + ez].transpose(2, 1, 0)
    out[dz0 : dz0 + ez, dy0 : dy0 + ey, dx0 : dx0 + ex] = (sub.astype(np.uint8)) * 255
    return out


def reference_image_from_geometry(
    *,
    origin: Tuple[float, float, float],
    spacing: Tuple[float, float, float],
    direction: Tuple[float, ...],
    size: Tuple[int, int, int],
) -> sitk.Image:
    """Build an empty SimpleITK reference image with the given geometry.

    Convenience for callers that have origin/spacing/direction/size as plain
    tuples (e.g. parsed from DICOM headers) but no actual pixel data on hand
    yet. The image is allocated as ``sitkUInt8`` with all zeros.
    """
    img = sitk.Image(int(size[0]), int(size[1]), int(size[2]), sitk.sitkUInt8)
    img.SetOrigin(tuple(float(x) for x in origin))
    img.SetSpacing(tuple(float(x) for x in spacing))
    img.SetDirection(tuple(float(x) for x in direction))
    return img
