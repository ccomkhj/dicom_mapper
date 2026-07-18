"""Round-trip tests for the DICOM-SEG builders (DM-1)."""

from __future__ import annotations

import io

import numpy as np
import pydicom

from dicom_mapper.core.highdicom_creation import (
    SegmentDefinition,
    create_multisegment_segmentation,
    create_segmentation,
)


_GLAND = ("T-9200B", "SRT", "Prostate")
_LESION = ("M-8000/3", "SRT", "Neoplasm")


def _roundtrip(seg) -> pydicom.Dataset:
    buf = io.BytesIO()
    seg.save_as(buf)
    buf.seek(0)
    return pydicom.dcmread(buf)


def test_multisegment_seg_has_two_labelled_segments(synthetic_mr_series) -> None:
    src = synthetic_mr_series(n=3, rows=8, cols=8)
    label_mask = np.zeros((3, 8, 8), dtype=np.uint8)
    label_mask[0, 1:3, 1:3] = 1   # gland on slice 0
    label_mask[2, 5:7, 5:7] = 2   # lesion on slice 2

    seg = create_multisegment_segmentation(
        src, label_mask,
        segments=[
            SegmentDefinition(1, "Gland", _GLAND, _GLAND),
            SegmentDefinition(2, "Lesion", _LESION, _LESION),
        ],
    )

    rt = _roundtrip(seg)
    assert rt.Modality == "SEG"
    assert len(rt.SegmentSequence) == 2
    assert [s.SegmentLabel for s in rt.SegmentSequence] == ["Gland", "Lesion"]


def test_seg_frames_reference_source_sop_instance_uids(synthetic_mr_series) -> None:
    src = synthetic_mr_series(n=3, rows=8, cols=8)
    label_mask = np.zeros((3, 8, 8), dtype=np.uint8)
    label_mask[0, 1:3, 1:3] = 1
    label_mask[2, 5:7, 5:7] = 2

    seg = create_multisegment_segmentation(
        src, label_mask,
        segments=[
            SegmentDefinition(1, "Gland", _GLAND, _GLAND),
            SegmentDefinition(2, "Lesion", _LESION, _LESION),
        ],
    )
    rt = _roundtrip(seg)

    source_uids = {ds.SOPInstanceUID for ds in src}
    referenced = {
        ref.ReferencedSOPInstanceUID
        for series in rt.ReferencedSeriesSequence
        for ref in series.ReferencedInstanceSequence
    }
    assert referenced <= source_uids
    assert referenced  # at least one frame references the source study


def test_single_segment_wrapper_still_produces_one_segment(synthetic_mr_series) -> None:
    src = synthetic_mr_series(n=3, rows=8, cols=8)
    mask = np.zeros((3, 8, 8), dtype=np.uint8)
    mask[1, 2:5, 2:5] = 1

    seg = create_segmentation(src, mask, category_code=_LESION, type_code=_LESION,
                              series_description="Lesion")

    rt = _roundtrip(seg)
    assert rt.Modality == "SEG"
    assert len(rt.SegmentSequence) == 1
    assert rt.SegmentSequence[0].SegmentLabel == "Lesion"


def test_seg_carries_research_disclaimer(synthetic_mr_series) -> None:
    src = synthetic_mr_series(n=2, rows=8, cols=8)
    label_mask = np.zeros((2, 8, 8), dtype=np.uint8)
    label_mask[0, 1:3, 1:3] = 1

    seg = create_multisegment_segmentation(
        src, label_mask, segments=[SegmentDefinition(1, "Gland", _GLAND, _GLAND)],
        research_disclaimer="Research use only",
    )

    assert _roundtrip(seg).ImageComments == "Research use only"


def test_multisegment_requires_segments(synthetic_mr_series) -> None:
    src = synthetic_mr_series(n=2, rows=8, cols=8)
    import pytest
    with pytest.raises(ValueError):
        create_multisegment_segmentation(
            src, np.zeros((2, 8, 8), dtype=np.uint8), segments=[],
        )
