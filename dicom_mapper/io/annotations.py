"""Ground-truth annotation ingest: annotation files -> aligned mask channels.

One entry point, :func:`load_case_masks`, turns every annotation file in a
case's directory into the two mask channels of the aligned contract,
rasterized onto the reference (T2) grid by physical position.

Accepted files are defined by ``_READERS`` (one entry per format, with where a
segment's name comes from). A broken contract raises; nothing falls back to an
empty mask.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Callable, Mapping, NamedTuple, Optional

import highdicom as hd
import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.errors import InvalidDicomError
from pydicom.misc import is_dicom
from pydicom.uid import SegmentationStorage

logger = logging.getLogger(__name__)

MASK_PROSTATE = "mask_prostate"
MASK_TARGET = "mask_target1"
MASK_CHANNELS = (MASK_PROSTATE, MASK_TARGET)

# Segment name -> mask channel; first match wins. The lesion rule comes first so
# that a name such as "prostate lesion 1" is a lesion, not the gland.
_CHANNEL_RULES = (
    (re.compile(r"target|lesion|tumou?r", re.IGNORECASE), MASK_TARGET),
    (re.compile(r"prostate|gland", re.IGNORECASE), MASK_PROSTATE),
)
_CHANNEL_RULES_TEXT = (
    "a name containing target/lesion/tumor is a lesion, "
    "a name containing prostate/gland is the gland"
)

# Segment-map values -> mask channel; ``None`` means "skip this segment".
_SEGMENT_MAP_TARGETS = {"prostate": MASK_PROSTATE, "target": MASK_TARGET, "ignore": None}

Segment = tuple[str, sitk.Image]  # (name, uint8 0/1 volume with geometry)


class _Reader(NamedTuple):
    """One accepted annotation format."""

    description: str  # shown when no reader accepts a file
    accepts: Callable[[Path], bool]  # cheap check: is this file in my format?
    read: Callable[[Path], list[Segment]]  # file -> named binary segments


def parse_segment_map(text: str) -> dict[str, str]:
    """Parse ``"Segment_1=prostate,Segment_2=target"`` into a segment map.

    Precondition: ``text`` holds one or more comma-separated
    ``<segment name>=prostate|target|ignore`` pairs, each name at most once.
    Raises ``ValueError`` otherwise.
    """
    segment_map: dict[str, str] = {}
    for pair in (p.strip() for p in text.split(",")):
        name, sep, target = (s.strip() for s in pair.partition("="))
        if not sep or not name or target not in _SEGMENT_MAP_TARGETS or name in segment_map:
            raise ValueError(
                f"Bad segment map entry {pair!r} in {text!r}: expected unique "
                f"'<segment name>={'|'.join(_SEGMENT_MAP_TARGETS)}' pairs"
            )
        segment_map[name] = target
    return segment_map


def load_case_masks(
    annotation_dir: Path,
    reference: sitk.Image,
    segment_map: Optional[Mapping[str, str]] = None,
) -> dict[str, np.ndarray]:
    """Rasterize a case's annotation files onto the reference grid.

    Args:
        annotation_dir: Directory holding the case's annotation files, searched
            recursively; dotfiles are ignored. Must exist. An empty directory
            means "annotated, nothing found" and yields all-zero masks.
        reference: The case's 3D reference volume (the T2 the model sees).
            Every segment is resampled nearest-neighbour onto its grid by
            physical position, so annotations in RAS space, on a coarser grid
            or cropped to a sub-extent still land on the right voxels.
        segment_map: Optional ``{segment name: "prostate"|"target"|"ignore"}``
            overriding the built-in name rule for those exact names.

    Returns:
        ``{"mask_prostate": m, "mask_target1": m}``; each ``m`` is a uint8 0/1
        array shaped ``(Z, Y, X)`` like ``sitk.GetArrayFromImage(reference)``.
        All lesion segments are OR-ed into ``mask_target1``.

    Raises:
        FileNotFoundError: ``annotation_dir`` is not a directory.
        ValueError: a bad ``segment_map`` value; an unsupported, unreadable or
            malformed file (per-format rules: the ``_READERS`` readers); a
            segment name that maps to no channel; a non-empty segment that is
            empty once resampled onto the reference. Messages name the file and
            segment.
    """
    annotation_dir = Path(annotation_dir)
    if not annotation_dir.is_dir():
        raise FileNotFoundError(f"Annotation directory not found: {annotation_dir}")
    if reference.GetDimension() != 3:
        raise ValueError(f"Reference must be a 3D volume, got {reference.GetDimension()}D")
    segment_map = dict(segment_map or {})
    bad = {k: v for k, v in segment_map.items() if v not in _SEGMENT_MAP_TARGETS}
    if bad:
        raise ValueError(
            f"Bad segment map values {bad}: expected one of {list(_SEGMENT_MAP_TARGETS)}"
        )

    shape = reference.GetSize()[::-1]  # sitk (X, Y, Z) -> numpy (Z, Y, X)
    masks = {channel: np.zeros(shape, dtype=np.uint8) for channel in MASK_CHANNELS}
    files = sorted(
        p for p in annotation_dir.rglob("*")
        if p.is_file() and not p.name.startswith(".")
    )
    for path in files:
        for name, segment in _reader_for(path).read(path):
            channel = _channel_for(name, segment_map, path)
            if channel is None:
                logger.info(f"  Annotation {path.name}: segment {name!r} ignored")
                continue
            masks[channel] |= _resample_to_reference(segment, reference, name, path)
            logger.info(f"  Annotation {path.name}: segment {name!r} -> {channel}")
    return masks


def _channel_for(name: str, segment_map: Mapping[str, str], path: Path) -> Optional[str]:
    if name in segment_map:
        return _SEGMENT_MAP_TARGETS[segment_map[name]]
    for pattern, channel in _CHANNEL_RULES:
        if pattern.search(name):
            return channel
    raise ValueError(
        f"{path}: cannot tell what segment {name!r} is ({_CHANNEL_RULES_TEXT}). "
        f"Rename it, or map it explicitly, e.g. '{name}=prostate' "
        f"(values: {', '.join(_SEGMENT_MAP_TARGETS)})."
    )


def _resample_to_reference(
    segment: sitk.Image, reference: sitk.Image, name: str, path: Path,
) -> np.ndarray:
    resampled = sitk.GetArrayFromImage(
        sitk.Resample(
            segment, reference, sitk.Transform(),
            sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8,
        )
    )
    if not resampled.any() and sitk.GetArrayViewFromImage(segment).any():
        raise ValueError(
            f"{path}: segment {name!r} does not overlap the reference T2 volume. "
            "The annotation belongs to another study or coordinate frame."
        )
    return resampled


# --- formats ---------------------------------------------------------------

_SLICER_SUFFIX = ".seg.nrrd"
_SLICER_NAME_KEY = re.compile(r"Segment(\d+)_Name")
_LABELMAP_SUFFIXES = (".nii.gz", ".nii", ".nrrd")


def _read_image(path: Path, what: str) -> sitk.Image:
    try:
        return sitk.ReadImage(str(path))
    except RuntimeError as exc:
        raise ValueError(f"{path}: unreadable {what}: {exc}") from exc


def _has_slicer_segment_fields(image: sitk.Image) -> bool:
    return any(_SLICER_NAME_KEY.fullmatch(k) for k in image.GetMetaDataKeys())


def _is_slicer_segmentation(path: Path) -> bool:
    return path.name.lower().endswith(_SLICER_SUFFIX)


def _read_slicer_segmentation(path: Path) -> list[Segment]:
    """Split a 3D Slicer segmentation into its named segments.

    Slicer (>= 4.11) stores non-overlapping segments as label values of one
    layer and overlapping ones in further layers (vector components), described
    by the ``SegmentN_Name`` / ``_LabelValue`` / ``_Layer`` header fields.
    SimpleITK converts the file's RAS/LPS space to LPS on read.
    """
    image = _read_image(path, "Slicer segmentation")
    if image.GetDimension() != 3:
        raise ValueError(f"{path}: expected a 3D segmentation, got {image.GetDimension()}D")
    keys = set(image.GetMetaDataKeys())
    indices = sorted(int(m.group(1)) for k in keys if (m := _SLICER_NAME_KEY.fullmatch(k)))
    if not indices:
        raise ValueError(f"{path}: no Slicer segment fields (SegmentN_Name) in the header")
    n_layers = image.GetNumberOfComponentsPerPixel()
    is_vector = image.GetPixelIDTypeAsString().startswith("vector")

    segments = []
    for i in indices:
        name = image.GetMetaData(f"Segment{i}_Name").strip()
        fields = {}
        for field in ("LabelValue", "Layer"):
            key = f"Segment{i}_{field}"
            if key not in keys:
                raise ValueError(
                    f"{path}: segment {name!r} has no {key} field "
                    "(re-save the segmentation with 3D Slicer 4.11 or newer)"
                )
            fields[field] = int(image.GetMetaData(key))
        if not 0 <= fields["Layer"] < n_layers:
            raise ValueError(
                f"{path}: segment {name!r} is on layer {fields['Layer']}, "
                f"but the file has {n_layers} layer(s)"
            )
        layer = sitk.VectorIndexSelectionCast(image, fields["Layer"]) if is_vector else image
        segments.append((name, sitk.Cast(layer == fields["LabelValue"], sitk.sitkUInt8)))
    return segments


def _labelmap_suffix(path: Path) -> Optional[str]:
    lower = path.name.lower()
    return next((s for s in _LABELMAP_SUFFIXES if lower.endswith(s)), None)


def _read_plain_labelmap(path: Path) -> list[Segment]:
    """A labelmap without segment names: one structure, named by the file stem.

    Any single non-zero label value is the structure; an all-zero file is an
    empty structure.
    """
    image = _read_image(path, "labelmap")
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(
            f"{path}: expected a 3D single-component labelmap, got "
            f"{image.GetDimension()}D with {image.GetNumberOfComponentsPerPixel()} components"
        )
    if _has_slicer_segment_fields(image):
        raise ValueError(
            f"{path}: carries 3D Slicer segment fields; rename it to end in "
            f"{_SLICER_SUFFIX} so its segment names are used"
        )
    labels = np.unique(sitk.GetArrayViewFromImage(image))
    labels = labels[labels != 0]
    if labels.size > 1:
        raise ValueError(
            f"{path}: plain labelmap holds labels {labels.tolist()}, but it carries "
            "no segment names, so it may hold only one structure. Save one file per "
            "structure (e.g. prostate.nii.gz, lesion1.nii.gz), or save it as a 3D "
            f"Slicer segmentation ({_SLICER_SUFFIX})."
        )
    name = path.name[: -len(_labelmap_suffix(path))]
    return [(name, sitk.Cast(image != 0, sitk.sitkUInt8))]


def _read_dicom_seg(path: Path) -> list[Segment]:
    """Split a BINARY DICOM SEG into its segments, named by ``SegmentLabel``.

    Any other DICOM object (an image, SR, RTSTRUCT, ...) is rejected here rather
    than reported as an unsupported file, so the message can say what it is.
    """
    try:
        header = pydicom.dcmread(path, stop_before_pixels=True)
    except (InvalidDicomError, OSError, ValueError) as exc:
        raise ValueError(f"{path}: unreadable DICOM file: {exc}") from exc
    sop_class = header.get("SOPClassUID")
    if sop_class != SegmentationStorage:
        kind = sop_class.name if sop_class else "an object without SOPClassUID"
        raise ValueError(
            f"{path}: DICOM object is {kind} (Modality={header.get('Modality', '?')!r}), "
            "not a Segmentation; only DICOM SEG annotations are supported"
        )
    try:
        seg = hd.seg.segread(path)
    # highdicom raises whatever attribute/key/value error the malformed content
    # trips first; re-raise as the contract error, naming the file.
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"{path}: unreadable DICOM SEG: {exc!r}") from exc
    if seg.segmentation_type != hd.seg.SegmentationTypeValues.BINARY:
        raise ValueError(
            f"{path}: {seg.segmentation_type.value} DICOM SEG is not supported; "
            "export the segmentation as a BINARY DICOM SEG"
        )
    segments = []
    for number in seg.segment_numbers:
        name = str(seg.get_segment_description(number).SegmentLabel).strip()
        try:
            volume = seg.get_volume(
                segment_numbers=[number], combine_segments=True, relabel=True,
            )
        except (RuntimeError, ValueError) as exc:
            raise ValueError(
                f"{path}: segment {name!r} cannot be read as a 3D volume: {exc}"
            ) from exc
        segments.append((name, _volume_to_sitk(volume.array, volume.affine)))
    return segments


def _volume_to_sitk(array: np.ndarray, affine: np.ndarray) -> sitk.Image:
    """Wrap a (slice, row, column) array whose ``affine`` maps indices to LPS mm."""
    affine = np.asarray(affine, dtype=float)
    # sitk axes are (x=column, y=row, z=slice): the reverse of the array axes.
    axes = [affine[:3, 2], affine[:3, 1], affine[:3, 0]]
    spacing = [float(np.linalg.norm(a)) for a in axes]
    direction = np.stack([a / s for a, s in zip(axes, spacing)], axis=1)
    image = sitk.GetImageFromArray((np.asarray(array) > 0).astype(np.uint8))
    image.SetSpacing(spacing)
    image.SetOrigin(affine[:3, 3].tolist())
    image.SetDirection(direction.flatten().tolist())
    return image


# First reader whose ``accepts`` matches wins, so a specific format must come
# before a more general one that would also accept its files.
_READERS: tuple[_Reader, ...] = (
    _Reader(
        f"3D Slicer segmentation ({_SLICER_SUFFIX}, names from SegmentN_Name)",
        _is_slicer_segmentation,
        _read_slicer_segmentation,
    ),
    _Reader(
        f"plain labelmap ({', '.join(_LABELMAP_SUFFIXES)}; one structure per file, "
        "named by the file stem)",
        lambda path: _labelmap_suffix(path) is not None,
        _read_plain_labelmap,
    ),
    _Reader(
        "BINARY DICOM SEG (any filename, recognised by SOP class; "
        "names from SegmentLabel)",
        is_dicom,  # Part 10 magic only; the SOP class is checked on read
        _read_dicom_seg,
    ),
)


def _reader_for(path: Path) -> _Reader:
    for reader in _READERS:
        if reader.accepts(path):
            return reader
    raise ValueError(
        f"{path}: unsupported annotation file; accepted: "
        + "; ".join(r.description for r in _READERS)
    )
