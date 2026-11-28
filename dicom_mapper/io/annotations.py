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

import numpy as np
import SimpleITK as sitk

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
        ValueError: a bad ``segment_map`` value; an unsupported or unreadable
            file; a segment name that maps to no channel; a non-empty segment
            that is empty once resampled onto the reference. Messages name the
            file and segment.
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


def _is_slicer_segmentation(path: Path) -> bool:
    return path.name.lower().endswith(_SLICER_SUFFIX)


def _read_slicer_segmentation(path: Path) -> list[Segment]:
    """Split a 3D Slicer segmentation into its named segments.

    Slicer (>= 4.11) stores non-overlapping segments as label values of one
    layer and overlapping ones in further layers (vector components), described
    by the ``SegmentN_Name`` / ``_LabelValue`` / ``_Layer`` header fields.
    SimpleITK converts the file's RAS/LPS space to LPS on read.
    """
    try:
        image = sitk.ReadImage(str(path))
    except RuntimeError as exc:
        raise ValueError(f"{path}: unreadable Slicer segmentation: {exc}") from exc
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
        layer =sitk.VectorIndexSelectionCast(image, fields["Layer"]) if is_vector else image
        segments.append((name, sitk.Cast(layer == fields["LabelValue"], sitk.sitkUInt8)))
    return segments


# First reader whose ``accepts`` matches wins, so a specific format must come
# before a more general one that would also accept its files.
_READERS: tuple[_Reader, ...] = (
    _Reader(
        f"3D Slicer segmentation ({_SLICER_SUFFIX}, names from SegmentN_Name)",
        _is_slicer_segmentation,
        _read_slicer_segmentation,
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
