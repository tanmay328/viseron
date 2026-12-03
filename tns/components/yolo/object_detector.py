"""YOLO object detector."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from tns.domains.object_detector import AbstractObjectDetector
from tns.domains.object_detector.detected_object import DetectedObject
from tns.exceptions import DomainNotReady
from tns.helpers.ultralytics_settings import set_ultralytics_settings

from .const import (
    COMPONENT,
    CONFIG_DEVICE,
    CONFIG_HALF_PRECISION,
    CONFIG_IOU,
    CONFIG_MIN_CONFIDENCE,
    CONFIG_MODEL_PATH,
    CONFIG_OBJECT_DETECTOR,
)

if TYPE_CHECKING:
    from ultralytics import YOLO as _YOLO  # noqa: F401
    from ultralytics.engine.results import Results

    from tns import TNS

LOGGER = logging.getLogger(__name__)

# Exposed at module scope for test monkeypatching; lazily imported in ObjectDetector.
YOLO: Any = None


def setup(vis: TNS, config: dict[str, Any], identifier: str) -> bool:
    """Set up the YOLO object_detector domain."""
    ObjectDetector(vis, config, identifier)

    return True


class ObjectDetector(AbstractObjectDetector):
    """YOLO object detection."""

    def __init__(
        self, vis: TNS, config: dict[str, Any], camera_identifier: str
    ) -> None:
        super().__init__(
            vis, COMPONENT, config[CONFIG_OBJECT_DETECTOR], camera_identifier
        )

        set_ultralytics_settings()

        yolo_cls = YOLO
        if yolo_cls is None:
            try:
                from ultralytics import YOLO as ULTRALYTICS_YOLO  # noqa: N814, PLC0415
            except ImportError as error:
                LOGGER.error("Optional dependency 'ultralytics' missing: %s", error)
                raise DomainNotReady(
                    f"Optional dependency 'ultralytics' missing: {error}"
                ) from error
            yolo_cls = ULTRALYTICS_YOLO

        try:
            model = Path(self._config[CONFIG_MODEL_PATH])
            self._detector = yolo_cls(model)
        except Exception as error:
            LOGGER.error("YOLO model file not loaded: %s", error)
            raise DomainNotReady from error

        LOGGER.info(f"Loaded YOLO model: {model}")
        LOGGER.info(f"Labels: {self._detector.names}")

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess frame before detection."""
        return np.array(frame)

    def postprocess(self, results: list[Results]) -> list[DetectedObject]:
        """Return yolo detections as DetectedObject."""
        objects = []

        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue

            classes_names = result.names
            boxes = result.boxes

            for i in range(len(boxes)):  # pylint: disable=consider-using-enumerate
                box = boxes[i]
                cls = int(box.cls[0])
                [x1, y1, x2, y2] = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                objects.append(
                    DetectedObject.from_absolute(
                        label=classes_names[cls],
                        confidence=float(box.conf),
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        frame_res=self._camera.resolution,
                        model_res=cast("tuple[int, int]", result.orig_shape[::-1]),
                    )
                )
        return objects

    def return_objects(self, frame: np.ndarray) -> list[DetectedObject]:
        """Perform object detection."""
        try:
            results = self._detector.predict(
                frame,
                conf=self._config[CONFIG_MIN_CONFIDENCE],
                iou=self._config[CONFIG_IOU],
                quantize=(16 if self._config[CONFIG_HALF_PRECISION] else 32),
                device=self._config[CONFIG_DEVICE],
                verbose=False,
            )
        except ValueError as error:
            LOGGER.error(f"Error calling yolo prediction check yolo config: {error}")
            return []

        # predict() is typed as returning an iterator/list of Results or Tensor, but
        # with stream=False (default) and a non-embedding model it is a list[Results].
        return self.postprocess(cast("list[Results]", results))

    def unload(self) -> None:
        """Unload the object detector."""
        super().unload()
        del self._detector
