"""Types for the EdgeTPU component."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

if TYPE_CHECKING:
    from tns.components.edgetpu import EdgeTPUClassification, EdgeTPUDetection


class EdgeTPUTNSData(TypedDict, total=False):
    """TypedDict for EdgeTPU TNS data."""

    image_classification: EdgeTPUClassification
    object_detector: EdgeTPUDetection
