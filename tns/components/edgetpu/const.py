"""EdgeTPU constants."""

from __future__ import annotations

import os
from typing import Final

from tns.const import CONFIG_DIR

COMPONENT: Final = "edgetpu"
ENV_EDGETPU_PYTHON: Final = "TNS_EDGETPU_PYTHON"

CONSECUTIVE_FAILURE_THRESHOLD = 10


def _default_edgetpu_path(container_dir: str, *native_parts: str) -> str:
    """Return container EdgeTPU asset path if present, else native TNS models path."""
    container_path = f"{container_dir}/{native_parts[-1]}"
    if os.path.exists(container_path):
        return container_path
    models_root = os.getenv("TNS_MODELS_DIR") or os.path.join(CONFIG_DIR, "models")
    return os.path.join(models_root, "edgetpu", *native_parts)


DEVICE_CPU = "cpu"
DEFAULT_DETECTOR_CPU_MODEL = _default_edgetpu_path(
    "/detectors/models/edgetpu", "efficientdet_lite3_cpu_model.tflite"
)
DEFAULT_DETECTOR_EDGETPU_MODEL = _default_edgetpu_path(
    "/detectors/models/edgetpu", "mobiledet_model.tflite"
)
DEFAULT_DETECTOR_LABEL_PATH = _default_edgetpu_path(
    "/detectors/models/edgetpu", "labels.txt"
)

DEFAULT_CLASSIFIER_CPU_MODEL = _default_edgetpu_path(
    "/classifiers/models/edgetpu",
    "classifiers",
    "tf2_mobilenet_v3_edgetpu_1.0_224_ptq_cpu.tflite",
)
DEFAULT_CLASSIFIER_EDGETPU_MODEL = _default_edgetpu_path(
    "/classifiers/models/edgetpu",
    "classifiers",
    "tf2_mobilenet_v3_edgetpu_1.0_224_ptq_edgetpu.tflite",
)
DEFAULT_CLASSIFIER_LABEL_PATH = _default_edgetpu_path(
    "/classifiers/models/edgetpu", "classifiers", "labels.txt"
)


# Object detector config constants
CONFIG_OBJECT_DETECTOR: Final = "object_detector"
CONFIG_MODEL_PATH = "model_path"
CONFIG_LABEL_PATH = "label_path"
CONFIG_DEVICE = "device"

DEFAULT_NAME = "edgetpu"
DEFAULT_MODEL_PATH: Final = None
DEFAULT_DEVICE: Final = None

DESC_COMPONENT = "EdgeTPU Configuration."
DESC_OBJECT_DETECTOR = "Object detector domain config."
DESC_MODEL_PATH = "Path to model."
DESC_LABEL_PATH = "Path to the file containing labels for the model."
DESC_DEVICE = (
    "Which EdgeTPU to use. "
    "Change this if you want to run on multiple devices or run on a specific one."
)

# Image classification config constants
CONFIG_IMAGE_CLASSIFICATION: Final = "image_classification"
CONFIG_CROP_CORRECTION = "crop_correction"

DESC_IMAGE_CLASSIFICATION = "Image classification domain config."
DESC_CROP_CORRECTION = (
    "Pad with this many pixels around the detected object.</br>"
    "The image sent to the classifier is cropped to the bounding box of the detected "
    "object. Without crop correction the accuracy of the classifier is reduced since "
    "most models are trained on images where the subject is centered in the image with "
    "some background around it."
)

DEFAULT_CROP_CORRECTION = 150


# Common config constants
DEFAULT_LABEL_PATH_MAP = {
    CONFIG_OBJECT_DETECTOR: DEFAULT_DETECTOR_LABEL_PATH,
    CONFIG_IMAGE_CLASSIFICATION: DEFAULT_CLASSIFIER_LABEL_PATH,
}
