"""EdgeTPU object detection."""

from __future__ import annotations

import ast
import logging
import multiprocessing as mp
import os
import shutil
import subprocess as sp
import sys
import threading
from abc import abstractmethod
from queue import Empty
from typing import TYPE_CHECKING, Any

import voluptuous as vol

from tns.domains import OptionalDomain, RequireDomain, setup_domain
from tns.domains.image_classification import (
    BASE_CONFIG_SCHEMA as IMAGE_CLASSIFICATION_BASE_CONFIG_SCHEMA,
    ImageClassificationResult,
)
from tns.domains.motion_detector.const import DOMAIN as MOTION_DETECTOR_DOMAIN
from tns.domains.object_detector import BASE_CONFIG_SCHEMA
from tns.domains.object_detector.const import CONFIG_CAMERAS
from tns.domains.object_detector.detected_object import DetectedObject
from tns.exceptions import ComponentNotReady, TNSError
from tns.helpers import pop_if_full
from tns.helpers.subprocess_worker import SubProcessWorker
from tns.helpers.validators import Maybe
from tns.watchdog.subprocess_watchdog import RestartablePopen

from .config import DeviceValidator, get_label_schema
from .const import (
    COMPONENT,
    CONFIG_DEVICE,
    CONFIG_IMAGE_CLASSIFICATION,
    CONFIG_LABEL_PATH,
    CONFIG_MODEL_PATH,
    CONFIG_OBJECT_DETECTOR,
    CONSECUTIVE_FAILURE_THRESHOLD,
    DEFAULT_CLASSIFIER_CPU_MODEL,
    DEFAULT_CLASSIFIER_EDGETPU_MODEL,
    DEFAULT_DETECTOR_CPU_MODEL,
    DEFAULT_DETECTOR_EDGETPU_MODEL,
    DEFAULT_DEVICE,
    DEFAULT_MODEL_PATH,
    DESC_COMPONENT,
    DESC_DEVICE,
    DESC_IMAGE_CLASSIFICATION,
    DESC_MODEL_PATH,
    DESC_OBJECT_DETECTOR,
    DEVICE_CPU,
    ENV_EDGETPU_PYTHON,
)

if TYPE_CHECKING:
    from queue import Queue

    import numpy as np

    from tns import TNS

LOGGER = logging.getLogger(__name__)


EDGETPU_SCHEMA = {
    vol.Optional(
        CONFIG_MODEL_PATH,
        default=DEFAULT_MODEL_PATH,
        description=DESC_MODEL_PATH,
    ): Maybe(str),
    vol.Optional(
        CONFIG_DEVICE, default=DEFAULT_DEVICE, description=DESC_DEVICE
    ): vol.Any(DeviceValidator(), [DeviceValidator()]),
}


CONFIG_SCHEMA = vol.Schema(
    {
        vol.Required(COMPONENT, description=DESC_COMPONENT): vol.Schema(
            {
                vol.Optional(
                    CONFIG_OBJECT_DETECTOR, description=DESC_OBJECT_DETECTOR
                ): BASE_CONFIG_SCHEMA.extend(
                    {**EDGETPU_SCHEMA, **get_label_schema(CONFIG_OBJECT_DETECTOR)}
                ),
                vol.Optional(
                    CONFIG_IMAGE_CLASSIFICATION, description=DESC_IMAGE_CLASSIFICATION
                ): IMAGE_CLASSIFICATION_BASE_CONFIG_SCHEMA.extend(
                    {**EDGETPU_SCHEMA, **get_label_schema(CONFIG_IMAGE_CLASSIFICATION)}
                ),
            }
        )
    },
    extra=vol.ALLOW_EXTRA,
)


def setup(vis: TNS, _config: dict) -> bool:
    """Set up the edgetpu component."""
    LOGGER.debug(f"Available devices: {available_devices()}")
    vis.data[COMPONENT] = {}
    return True


def setup_domains(vis: TNS, config: dict) -> None:
    """Set up edgetpu domains."""
    config = config[COMPONENT]

    if config.get(CONFIG_OBJECT_DETECTOR, None):
        for camera_identifier in config[CONFIG_OBJECT_DETECTOR][CONFIG_CAMERAS]:
            setup_domain(
                vis,
                COMPONENT,
                CONFIG_OBJECT_DETECTOR,
                config,
                identifier=camera_identifier,
                require_domains=[
                    RequireDomain(
                        domain="camera",
                        identifier=camera_identifier,
                    )
                ],
            )
    if config.get(CONFIG_IMAGE_CLASSIFICATION, None):
        for camera_identifier in config[CONFIG_IMAGE_CLASSIFICATION][CONFIG_CAMERAS]:
            setup_domain(
                vis,
                COMPONENT,
                CONFIG_IMAGE_CLASSIFICATION,
                config,
                identifier=camera_identifier,
                require_domains=[
                    RequireDomain(
                        domain="camera",
                        identifier=camera_identifier,
                    )
                ],
                optional_domains=[
                    OptionalDomain(
                        domain=MOTION_DETECTOR_DOMAIN,
                        identifier=camera_identifier,
                    ),
                ],
            )


def unload(vis: TNS) -> None:
    """Unload the edgetpu component."""
    vis.data.pop(COMPONENT, None)


def find_edgetpu_python() -> str:
    """Return the Python interpreter used to run EdgeTPU helpers and inference."""
    env_python = os.getenv(ENV_EDGETPU_PYTHON)
    if env_python:
        if os.path.isfile(env_python):
            return env_python
        raise ComponentNotReady(
            f"{ENV_EDGETPU_PYTHON} is set to '{env_python}', "
            "but that interpreter does not exist"
        )

    if os.path.isfile("/usr/bin/python3.9"):
        return "/usr/bin/python3.9"

    python39 = shutil.which("python3.9")
    if python39:
        return python39

    return sys.executable


def _run_edgetpu_python(script: str, *args: str) -> Any:
    """Execute a helper snippet in the EdgeTPU Python interpreter."""
    python_exe = find_edgetpu_python()
    try:
        result = sp.run(
            [python_exe, "-c", script, *args],
            capture_output=True,
            text=True,
            check=True,
        )
    except sp.CalledProcessError as error:
        stderr = (error.stderr or "").strip()
        if (
            "ModuleNotFoundError" in stderr
            or "ImportError" in stderr
            or "No module named" in stderr
        ):
            LOGGER.error(
                "EdgeTPU interpreter '%s' is missing required packages "
                "(pycoral / tflite_runtime): %s",
                python_exe,
                stderr,
            )
            raise ComponentNotReady(
                f"Optional dependency missing for edgetpu in '{python_exe}': {stderr}"
            ) from error
        LOGGER.error(
            "EdgeTPU helper command failed in '%s': %s",
            python_exe,
            stderr or error,
        )
        raise
    return ast.literal_eval(result.stdout)


def available_devices() -> list[str]:
    """Get available devices by running list_edge_tpus in the EdgeTPU interpreter."""
    try:
        return _run_edgetpu_python(
            "from pycoral.utils.edgetpu import list_edge_tpus;print(list_edge_tpus())"
        )
    except Exception as error:
        LOGGER.error(f"Failed to get available devices: {error}")
        raise


def read_label_file(file_path: str) -> dict[int, str]:
    """Read label file by running read_label_file in the EdgeTPU interpreter."""
    try:
        return _run_edgetpu_python(
            "import sys; "
            "from pycoral.utils.dataset import read_label_file; "
            "print(read_label_file(sys.argv[1]))",
            file_path,
        )
    except Exception as error:
        LOGGER.error(f"Failed to read label file: {error}")
        raise


def get_available_devices() -> list[str]:
    """Get available devices by running list_edge_tpus in the EdgeTPU interpreter."""
    return available_devices()


def get_model_size(process_queue: Queue) -> None:
    """Get model size by sending a job to the subprocess."""
    process_queue.put("get_model_size")


def get_default_device(device: str | list[str]) -> str | list[str]:
    """Get default device based on what's available.

    Returns user configured device if it has been set.
    """
    if device:
        return device

    _available_devices = get_available_devices()
    if _available_devices:
        return ":0"
    return DEVICE_CPU


def get_default_model(domain: str, model: str, device: str | list[str]) -> str:
    """Get default model based on chosen device.

    Returns user configured model if it has been set.
    """
    if model:
        return model

    if domain == CONFIG_OBJECT_DETECTOR:
        if device == DEVICE_CPU:
            return DEFAULT_DETECTOR_CPU_MODEL
        return DEFAULT_DETECTOR_EDGETPU_MODEL

    if domain == CONFIG_IMAGE_CLASSIFICATION:
        if device == DEVICE_CPU:
            return DEFAULT_CLASSIFIER_CPU_MODEL
        return DEFAULT_CLASSIFIER_EDGETPU_MODEL

    raise ValueError(f"Unsupported domain: {domain}")


class MakeInterpreterError(TNSError):
    """Error raised on all failures to make interpreter."""


class EdgeTPU(SubProcessWorker):
    """EdgeTPU interface."""

    def __init__(
        self,
        vis: TNS,
        config: dict,
        domain: str,
    ) -> None:
        self._config = config
        self._domain = domain
        try:
            self._device = get_default_device(config[CONFIG_DEVICE])
            self._model = get_default_model(
                domain, config[CONFIG_MODEL_PATH], self._device
            )
            self.labels = read_label_file(config[CONFIG_LABEL_PATH])
        except (ComponentNotReady, sp.CalledProcessError, OSError) as error:
            LOGGER.error("EdgeTPU %s is not ready: %s", domain, error)
            raise MakeInterpreterError(
                f"EdgeTPU {domain} failed to initialize: {error}"
            ) from error

        LOGGER.debug(
            f"Loading interpreter with device {self._device}, model {self._model}"
        )
        LOGGER.debug(f"Using labels from {config[CONFIG_LABEL_PATH]}")

        self._result_queues: dict[str, Queue] = {}
        self._process_initialization_done = mp.Event()
        self._process_initialization_error = mp.Event()
        self._reload_lock = threading.Lock()
        self._consecutive_failures = 0
        super().__init__(vis, f"{COMPONENT}.{domain}")
        self.initialize()

    def initialize(self) -> None:
        """Initialize EdgeTPU."""
        self._process_initialization_done.wait(30)
        if (
            not self._process_initialization_done.is_set()
            or self._process_initialization_error.is_set()
        ):
            LOGGER.error("Failed to load EdgeTPU in subprocess")
            self.stop()
            raise MakeInterpreterError

        self._model_size_event = mp.Event()
        self._model_width = 0
        self._model_height = 0
        get_model_size(self._process_queue)
        self._model_size_event.wait(10)
        if not self._model_size_event.is_set():
            LOGGER.error("Failed to get model size")
            self.stop()
            raise MakeInterpreterError

    @abstractmethod
    def post_process(self, item) -> None:
        """Post process after invoke."""

    def reload_if_needed(self) -> None:
        """Reload the interpreter if it fails 10 times in a row."""
        with self._reload_lock:
            self._consecutive_failures += 1
            if self._consecutive_failures >= CONSECUTIVE_FAILURE_THRESHOLD:
                try:
                    LOGGER.warning(
                        "Reloading EdgeTPU interpreter after "
                        f"{self._consecutive_failures} consecutive failures."
                    )
                    self.stop()
                    self.start()
                except Exception:  # pylint: disable=broad-except
                    LOGGER.exception("Failed to reload EdgeTPU interpreter")
                finally:
                    self._consecutive_failures = 0

    def spawn_subprocess(self) -> RestartablePopen:
        """Spawn subprocess."""
        device = self._device
        if isinstance(device, list):
            device = ",".join(device)
        command = [
            find_edgetpu_python(),
            "-u",
            "-m",
            "tns.components.edgetpu.edgetpu_subprocess",
            "--manager-port",
            str(self._server_port),
            "--manager-authkey",
            str(self._authkey_store.authkey),
            "--device",
            str(device),
            "--model",
            str(self._model),
            "--model-type",
            str(self._domain),
            "--loglevel",
            "DEBUG",
        ]
        package_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..", "..")
        )
        env = os.environ.copy()
        existing_pythonpath = env.get("PYTHONPATH", "")
        if existing_pythonpath:
            entries = existing_pythonpath.split(os.pathsep)
            if package_root not in entries:
                env["PYTHONPATH"] = os.pathsep.join([package_root, existing_pythonpath])
        else:
            env["PYTHONPATH"] = package_root

        return RestartablePopen(
            command,
            name=self.subprocess_name,
            stdout=self._log_pipe,
            stderr=self._log_pipe,
            env=env,
        )

    def invoke(
        self,
        frame: np.ndarray,
        camera_identifier: str,
        result_queue: Queue,
        frame_resolution: tuple[int, int],
    ):
        """Invoke interpreter."""
        self._result_queues[camera_identifier] = result_queue
        pop_if_full(
            self.input_queue,
            {
                "frame": frame,
                "camera_identifier": camera_identifier,
                "frame_resolution": frame_resolution,
            },
        )
        try:
            item = result_queue.get(timeout=3)
        except Empty:
            return None
        return item["result"]

    def work_output(self, item) -> None:
        """Put result into queue."""
        if item == "init_done":
            self._process_initialization_done.set()
            LOGGER.debug("EdgeTPU initialized")
            return

        if item == "init_failed":
            LOGGER.error("Failed to initialize EdgeTPU")
            self._process_initialization_error.set()
            self._process_initialization_done.set()
            return

        if item.get("get_model_size", None):
            self._model_width = item["get_model_size"]["model_width"]
            self._model_height = item["get_model_size"]["model_height"]
            self._model_size_event.set()
            return

        self.post_process(item)
        pop_if_full(self._result_queues[item["camera_identifier"]], item)

    @property
    def model_width(self) -> int:
        """Return trained model width."""
        return self._model_width

    @property
    def model_height(self) -> int:
        """Return trained model height."""
        return self._model_height


class EdgeTPUDetection(EdgeTPU):
    """EdgeTPU object detector interface."""

    def post_process(self, item) -> None:
        """Post process detections."""
        processed_objects = [
            DetectedObject.from_absolute(
                self.labels.get(obj["label"], obj["label"]),
                float(obj["score"]),
                obj["bbox"]["xmin"],
                obj["bbox"]["ymin"],
                obj["bbox"]["xmax"],
                obj["bbox"]["ymax"],
                frame_res=item["frame_resolution"],
                model_res=(self.model_width, self.model_height),
            )
            for obj in item["result"]
        ]
        item["result"] = processed_objects


class EdgeTPUClassification(EdgeTPU):
    """EdgeTPU image classification interface."""

    def post_process(self, item) -> None:
        """Post process classifications."""
        processed_classes = [
            ImageClassificationResult(
                item["camera_identifier"],
                self.labels.get(classification["label"], classification["label"]),
                classification["score"],
            )
            for classification in item["result"]
        ]
        item["result"] = processed_classes
