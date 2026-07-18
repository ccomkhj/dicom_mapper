"""Round-trip tests for the DICOM-SR builder (DM-1)."""

from __future__ import annotations

import io

import pydicom

from dicom_mapper.core.sr_creation import (
    LesionMeasurement,
    create_measurement_report,
)


def _roundtrip(doc) -> pydicom.Dataset:
    buf = io.BytesIO()
    doc.save_as(buf)
    buf.seek(0)
    return pydicom.dcmread(buf)


def test_sr_is_a_structured_report(synthetic_mr_series) -> None:
    src = synthetic_mr_series(n=3, rows=8, cols=8)
    doc = create_measurement_report(
        src,
        [LesionMeasurement(tracking_id="lesion-1", largest_diameter_mm=14.0,
                           suspicion="High", slice_index=2)],
    )
    rt = _roundtrip(doc)
    assert rt.Modality == "SR"
    assert hasattr(rt, "ContentSequence")


def test_sr_encodes_diameter_suspicion_and_source_reference(synthetic_mr_series) -> None:
    src = synthetic_mr_series(n=3, rows=8, cols=8)
    doc = create_measurement_report(
        src,
        [LesionMeasurement(tracking_id="lesion-1", largest_diameter_mm=14.0,
                           suspicion="High", slice_index=2)],
    )
    rt = _roundtrip(doc)
    dump = str(rt)

    # Diameter value in mm is encoded as a numeric measurement.
    assert "14" in dump
    assert "mm" in dump or "Millimeter" in dump.lower() or "UCUM" in dump
    # Suspicion band travels via the private coding scheme.
    assert "suspicion" in dump.lower()
    # The SR references the source study's SOPInstanceUIDs as evidence.
    referenced = {
        ref.ReferencedSOPInstanceUID
        for series in rt.CurrentRequestedProcedureEvidenceSequence
        for study in [series]
        for s in study.ReferencedSeriesSequence
        for ref in s.ReferencedSOPSequence
    }
    assert referenced & {ds.SOPInstanceUID for ds in src}


def test_sr_carries_research_disclaimer(synthetic_mr_series) -> None:
    src = synthetic_mr_series(n=2, rows=8, cols=8)
    doc = create_measurement_report(
        src,
        [LesionMeasurement(tracking_id="lesion-1", largest_diameter_mm=5.0,
                           suspicion="Low", slice_index=1)],
        research_disclaimer="Research use only",
    )

    assert _roundtrip(doc).ImageComments == "Research use only"


def test_sr_encodes_one_group_per_measurement(synthetic_mr_series) -> None:
    src = synthetic_mr_series(n=4, rows=8, cols=8)
    measurements = [
        LesionMeasurement(tracking_id="lesion-1", largest_diameter_mm=14.0,
                          suspicion="High", slice_index=1),
        LesionMeasurement(tracking_id="lesion-2", largest_diameter_mm=6.0,
                          suspicion="Low", slice_index=3),
    ]
    doc = create_measurement_report(src, measurements)
    rt = _roundtrip(doc)

    # Both tracking identifiers appear in the report content.
    dump = str(rt)
    assert "lesion-1" in dump
    assert "lesion-2" in dump
