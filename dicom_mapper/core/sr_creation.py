"""DICOM Structured Report (SR) construction for per-lesion measurements.

Framework-agnostic: the measurement contract (:class:`LesionMeasurement`) is
defined here so callers (e.g. cancer_detector) map their own findings onto it;
``dicom_mapper`` never depends on the caller. Produces a TID-1500-style
Comprehensive 3D SR referencing the source image series.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import highdicom as hd
import numpy as np
from pydicom.dataset import Dataset
from pydicom.sr.codedict import codes


# Private coding scheme for the coarse AI suspicion band (there is no standard
# code for a model-derived Low/Intermediate/High band). Neutral to the caller —
# this library never names a specific consumer.
_SUSPICION_SCHEME = "99DCMMAPPER"
_SUSPICION_NAME = hd.sr.CodedConcept(
    value="AI-SUSPICION", scheme_designator=_SUSPICION_SCHEME,
    meaning="AI suspicion band",
)
# Generic "Imaging" procedure (SNOMED CT), used as procedure_reported.
_IMAGING_PROCEDURE = hd.sr.CodedConcept(
    value="363679005", scheme_designator="SCT", meaning="Imaging",
)


@dataclass
class LesionMeasurement:
    """One lesion's measurements for the SR (framework-agnostic contract).

    Attributes:
        tracking_id: Stable identifier for the lesion (e.g. "lesion-1").
        largest_diameter_mm: Largest in-plane diameter in millimetres.
        suspicion: Coarse band label, e.g. "Low"/"Intermediate"/"High".
        slice_index: Index into the source-image series the lesion is measured
            on (resolved to that image's SOPInstanceUID).
        centroid_xy: Optional (column, row) point within the referenced image;
            defaults to the image centre when omitted.
    """
    tracking_id: str
    largest_diameter_mm: float
    suspicion: str
    slice_index: int
    centroid_xy: Optional[Tuple[float, float]] = None


def _suspicion_evaluation(suspicion: str) -> hd.sr.QualitativeEvaluation:
    return hd.sr.QualitativeEvaluation(
        name=_SUSPICION_NAME,
        value=hd.sr.CodedConcept(
            value=suspicion.upper().replace(" ", "_"),
            scheme_designator=_SUSPICION_SCHEME,
            meaning=f"{suspicion} suspicion",
        ),
    )


def _measurement_group(
    measurement: LesionMeasurement, source_images: Sequence[Dataset],
) -> hd.sr.PlanarROIMeasurementsAndQualitativeEvaluations:
    ref = source_images[measurement.slice_index]
    if measurement.centroid_xy is not None:
        point = [float(measurement.centroid_xy[0]), float(measurement.centroid_xy[1])]
    else:
        point = [float(ref.Columns) / 2.0, float(ref.Rows) / 2.0]

    region = hd.sr.ImageRegion(
        graphic_type=hd.sr.GraphicTypeValues.POINT,
        graphic_data=np.array([point]),
        source_image=hd.sr.SourceImageForRegion.from_source_image(ref),
    )
    diameter = hd.sr.Measurement(
        name=codes.SCT.Diameter,
        value=float(measurement.largest_diameter_mm),
        unit=codes.UCUM.Millimeter,
    )
    return hd.sr.PlanarROIMeasurementsAndQualitativeEvaluations(
        tracking_identifier=hd.sr.TrackingIdentifier(
            uid=hd.UID(), identifier=measurement.tracking_id,
        ),
        referenced_region=region,
        measurements=[diameter],
        qualitative_evaluations=[_suspicion_evaluation(measurement.suspicion)],
    )


def create_measurement_report(
    source_images: List[Dataset],
    measurements: Sequence[LesionMeasurement],
    series_number: int = 200,
    series_description: str = "AI findings",
    instance_number: int = 1,
    manufacturer: str = "dicom_mapper",
    device_name: str = "dicom_mapper",
    research_disclaimer: Optional[str] = None,
) -> hd.sr.Comprehensive3DSR:
    """
    Build a Comprehensive 3D SR from a list of per-lesion measurements.

    Args:
        source_images: Source DICOM datasets (the evidence the SR references),
            in the same z-sorted order the measurements' ``slice_index`` uses.
        measurements: Per-lesion measurement contract objects.
        manufacturer: Equipment manufacturer recorded on the object. Defaults
            to this library; callers should pass their own name.
        device_name: Name recorded for the device observer.
        research_disclaimer: When given, recorded as Image Comments so the
            object's research-use status is unambiguous inside PACS.
    """
    if not source_images:
        raise ValueError("No source images provided.")

    groups = [_measurement_group(m, source_images) for m in measurements]

    observer = hd.sr.ObserverContext(
        observer_type=codes.DCM.Device,
        observer_identifying_attributes=hd.sr.DeviceObserverIdentifyingAttributes(
            uid=hd.UID(), name=device_name,
        ),
    )
    report = hd.sr.MeasurementReport(
        observation_context=hd.sr.ObservationContext(
            observer_device_context=observer,
        ),
        procedure_reported=_IMAGING_PROCEDURE,
        imaging_measurements=groups,
    )

    doc = hd.sr.Comprehensive3DSR(
        evidence=source_images,
        content=report[0],
        series_instance_uid=hd.UID(),
        series_number=series_number,
        sop_instance_uid=hd.UID(),
        instance_number=instance_number,
        manufacturer=manufacturer,
        series_description=series_description,
    )
    if research_disclaimer:
        doc.ImageComments = research_disclaimer
    return doc
