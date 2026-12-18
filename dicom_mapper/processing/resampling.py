import SimpleITK as sitk
import numpy as np
from PIL import Image
from pathlib import Path
from typing import Tuple, List, Optional
import logging

from dicom_mapper.io.dicom import select_volume_files

logger = logging.getLogger(__name__)


class VolumeResampler:
    """Handles resampling of volumes to a reference grid using SimpleITK."""

    def load_dicom_series_as_sitk(
        self,
        dicom_dir: Path,
        series_uid: Optional[str] = None,
        highest_b: bool = False,
    ) -> sitk.Image:
        """
        Load one DICOM series as a volume using SimpleITK's native reader.

        This is the recommended approach as it correctly handles all spatial
        metadata (origin, spacing, direction) without manual extraction.

        Args:
            dicom_dir: Directory containing the series' DICOM files.
            series_uid: SeriesInstanceUID to load. May be omitted only when
                ``dicom_dir`` holds exactly one series; vendor exports often
                keep a whole study in one directory.
            highest_b: For a multi-b diffusion series, load the highest b-value
                (see :func:`dicom_mapper.io.dicom.select_volume_files`).

        Returns:
            SimpleITK Image with correct spatial metadata.

        Raises:
            ValueError: ``series_uid`` is not in ``dicom_dir``, it is omitted
                and the directory does not hold exactly one series, or the
                series is not a single volume.
        """
        dicom_dir_str = str(dicom_dir)
        reader = sitk.ImageSeriesReader()
        found = list(reader.GetGDCMSeriesIDs(dicom_dir_str))
        if series_uid is None:
            if len(found) != 1:
                raise ValueError(
                    f"Expected exactly one DICOM series in {dicom_dir}, found "
                    f"{len(found)}; pass series_uid to choose one"
                )
            series_uid = found[0]
        elif series_uid not in found:
            raise ValueError(f"Series {series_uid} not found in {dicom_dir}")

        dicom_names = select_volume_files(
            reader.GetGDCMSeriesFileNames(dicom_dir_str, series_uid), highest_b,
        )
        reader.SetFileNames(dicom_names)

        # Load with metadata
        reader.MetaDataDictionaryArrayUpdateOn()
        reader.LoadPrivateTagsOn()

        volume = reader.Execute()

        logger.debug(
            f"Loaded DICOM series {series_uid} from {dicom_dir}: "
            f"Size={volume.GetSize()}, Spacing={volume.GetSpacing()}, "
            f"Origin={volume.GetOrigin()}"
        )

        return volume

    def load_png_series_as_sitk(
        self, 
        images_dir: Path, 
        spacing: Tuple[float, float, float],
        origin: Tuple[float, float, float] = (0, 0, 0),
        direction: Optional[Tuple[float, ...]] = None
    ) -> sitk.Image:
        """Load a sequence of PNG files as a 3D SimpleITK volume."""
        png_files = sorted(images_dir.glob("*.png"))
        if not png_files:
            raise ValueError(f"No PNG files found in {images_dir}")

        slices = []
        for png_file in png_files:
            img = np.array(Image.open(png_file))
            slices.append(img)

        # Stack into (Z, Y, X)
        volume = np.stack(slices, axis=0)
        
        sitk_img = sitk.GetImageFromArray(volume)
        sitk_img.SetSpacing(spacing)
        sitk_img.SetOrigin(origin)
        if direction:
            if len(direction) == 6:
                # DICOM ImageOrientationPatient is 6 values
                # SimpleITK requires a 9-element flattened 3x3 matrix
                # The columns of the matrix are the direction vectors
                row_dir = np.array(direction[:3])
                col_dir = np.array(direction[3:])
                slice_dir = np.cross(row_dir, col_dir)
                
                # Construct matrix with vectors as columns: [row_dir, col_dir, slice_dir]
                # Then flatten row-major
                matrix = np.stack([row_dir, col_dir, slice_dir], axis=1)
                direction = tuple(matrix.flatten())
                
            sitk_img.SetDirection(direction)
        
        return sitk_img

    def resample_to_reference(
        self, 
        moving: sitk.Image, 
        reference: sitk.Image,
        interpolation: str = "linear"
    ) -> sitk.Image:
        """Resample a moving image to the reference image's grid."""
        interpolator = sitk.sitkLinear if interpolation == "linear" else sitk.sitkNearestNeighbor
        
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(reference)
        resampler.SetInterpolator(interpolator)
        resampler.SetDefaultPixelValue(0)
        resampler.SetTransform(sitk.Transform())
        
        return resampler.Execute(moving)

    def create_reference_from_meta(self, meta: dict, num_slices: int) -> sitk.Image:
        """Create an empty reference SimpleITK image from DICOM metadata."""
        size = (meta["Columns"], meta["Rows"], num_slices)
        spacing = (meta["PixelSpacing"][0], meta["PixelSpacing"][1], meta.get("SliceThickness", 1.0))
        origin = meta.get("Origin", (0, 0, 0))
        direction = meta.get("ImageOrientationPatient", (1, 0, 0, 0, 1, 0))
        
        # sitk direction is 3x3 matrix (flattened row-major)
        # Columns of the matrix are direction cosines for each axis
        # DICOM ImageOrientationPatient: first 3 = row direction (X), next 3 = column direction (Y)
        if len(direction) == 6:
            row_dir = np.array(direction[:3])  # Image X axis direction
            col_dir = np.array(direction[3:])  # Image Y axis direction
            slice_dir = np.cross(row_dir, col_dir)  # Image Z axis direction
            # Stack as columns, then flatten row-major for SimpleITK
            direction_matrix = np.stack([row_dir, col_dir, slice_dir], axis=1).flatten().tolist()
        else:
            direction_matrix = direction

        ref_img = sitk.Image(size, sitk.sitkFloat32)
        ref_img.SetSpacing(spacing)
        ref_img.SetOrigin(origin)
        ref_img.SetDirection(direction_matrix)
        
        return ref_img
