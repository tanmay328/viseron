"""Runtime component metadata registry and live status diagnostics."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tns.components import Component, ComponentErrorSource
from tns.components.go2rtc import find_go2rtc_binary
from tns.const import CORE_COMPONENTS, DEFAULT_COMPONENTS, FAILED, LOADED, LOADING
from tns.helpers.platform import (
    find_ffmpeg_binary,
    find_ffprobe_binary,
    find_mp4box_binary,
)
from tns.helpers.schema_serializer import json_safe, serialize_component_schema

if TYPE_CHECKING:
    from tns import TNS


@dataclass(frozen=True)
class ComponentMetadata:
    """Static metadata and runtime dependency specification for a component."""

    name: str
    title: str
    description: str
    tags: tuple[str, ...]
    category: str | None
    domains: tuple[str, ...]
    internal: bool = False
    required_packages: tuple[str, ...] = ()
    required_binaries: tuple[str, ...] = ()
    platforms: tuple[str, ...] = ("windows", "linux")
    yaml_template: str = ""


_REGISTRY_ITEMS: tuple[ComponentMetadata, ...] = (
    ComponentMetadata(
        name="background_subtractor",
        title="Background Subtractor",
        description=(
            "Detects motion using OpenCV background subtraction algorithms "
            "for efficient video analysis."
        ),
        tags=("motion_detector",),
        category=None,
        domains=("motion_detector",),
        yaml_template=(
            "background_subtractor:\n"
            "  motion_detector:\n"
            "    cameras:\n"
            "      camera_1:\n"
            "        fps: 1\n"
        ),
    ),
    ComponentMetadata(
        name="codeprojectai",
        title="Codeproject.AI",
        description=(
            "Runs a fast, local, and open-source AI server for detection "
            "and recognition tasks."
        ),
        tags=("face_recognition", "license_plate_recognition", "object_detector"),
        category=None,
        domains=("face_recognition", "license_plate_recognition", "object_detector"),
        required_packages=("codeprojectai",),
        yaml_template=(
            "codeprojectai:\n"
            "  host: 127.0.0.1\n"
            "  port: 32168\n"
            "  object_detector:\n"
            "    cameras:\n"
            "      camera_1:\n"
            "        fps: 1\n"
        ),
    ),
    ComponentMetadata(
        name="compreface",
        title="CompreFace",
        description=(
            "Provides open-source face recognition that is easy to integrate "
            "into any system."
        ),
        tags=("face_recognition",),
        category=None,
        domains=("face_recognition",),
        required_packages=("compreface",),
        yaml_template=(
            "compreface:\n"
            "  host: 127.0.0.1\n"
            "  port: 8000\n"
            "  face_recognition:\n"
            "    recognition_api_key: !secret compreface_api_key\n"
            "    cameras:\n"
            "      camera_1: {}\n"
        ),
    ),
    ComponentMetadata(
        name="darknet",
        title="Darknet",
        description=(
            "State of the art Object Detection using the YOLOv7, YOLOv4 "
            "and YOLOv3 framework."
        ),
        tags=("object_detector",),
        category=None,
        domains=("object_detector",),
        yaml_template=(
            "darknet:\n"
            "  object_detector:\n"
            "    cameras:\n"
            "      camera_1:\n"
            "        fps: 1\n"
            "        labels:\n"
            "          - label: person\n"
            "            confidence: 0.75\n"
        ),
    ),
    ComponentMetadata(
        name="data_stream",
        title="Data Stream",
        description=(
            "Internal publish/subscribe event and data bus coordinating "
            "TNS components and domains."
        ),
        tags=("system",),
        category="required",
        domains=(),
        internal=True,
        yaml_template="",
    ),
    ComponentMetadata(
        name="deepstack",
        title="DeepStack",
        description=(
            "Performs object and face detection using DeepStack AI models "
            "on local devices."
        ),
        tags=("object_detector", "face_recognition"),
        category=None,
        domains=("face_recognition", "object_detector"),
        required_packages=("deepstack",),
        yaml_template=(
            "deepstack:\n"
            "  host: 127.0.0.1\n"
            "  port: 5000\n"
            "  object_detector:\n"
            "    cameras:\n"
            "      camera_1:\n"
            "        fps: 1\n"
        ),
    ),
    ComponentMetadata(
        name="discord",
        title="Discord",
        description=(
            "Sends notifications to Discord channels using webhooks integration."
        ),
        tags=("notification",),
        category=None,
        domains=(),
        yaml_template=(
            "discord:\n"
            "  webhook_url: !secret discord_webhook_url\n"
            "  cameras:\n"
            "    camera_1: {}\n"
        ),
    ),
    ComponentMetadata(
        name="dlib",
        title="dlib",
        description=(
            "Offers face recognition and machine learning tools using the "
            "dlib C++ toolkit."
        ),
        tags=("face_recognition",),
        category=None,
        domains=("face_recognition",),
        required_packages=("dlib", "face_recognition", "PIL", "sklearn"),
        yaml_template=(
            "dlib:\n  face_recognition:\n    cameras:\n      camera_1: {}\n"
        ),
    ),
    ComponentMetadata(
        name="edgetpu",
        title="Google Coral EdgeTPU",
        description=(
            "Provides fast, efficient, and private AI inferencing with "
            "Google Coral EdgeTPU."
        ),
        tags=("image_classification", "object_detector"),
        category=None,
        domains=("image_classification", "object_detector"),
        required_packages=("tflite_runtime", "pycoral"),
        yaml_template=(
            "edgetpu:\n"
            "  object_detector:\n"
            "    cameras:\n"
            "      camera_1:\n"
            "        fps: 1\n"
        ),
    ),
    ComponentMetadata(
        name="fastalpr",
        title="fastALPR",
        description=(
            "Local, in-process license plate recognition using ONNX models. "
            "No external server required."
        ),
        tags=("license_plate_recognition",),
        category="new",
        domains=("license_plate_recognition",),
        required_packages=("fast_alpr",),
        yaml_template=(
            "fastalpr:\n"
            "  license_plate_recognition:\n"
            "    cameras:\n"
            "      camera_1: {}\n"
        ),
    ),
    ComponentMetadata(
        name="ffmpeg",
        title="FFmpeg",
        description=(
            "Handles video, audio, and multimedia streams using FFmpeg "
            "libraries and tools."
        ),
        tags=("camera",),
        category="choose_one",
        domains=("camera",),
        required_binaries=("ffmpeg", "ffprobe"),
        yaml_template=(
            "ffmpeg:\n"
            "  camera:\n"
            "    camera_1:\n"
            "      name: Camera 1\n"
            "      host: 192.168.1.10\n"
            "      port: 554\n"
            "      path: /Streaming/Channels/101/\n"
        ),
    ),
    ComponentMetadata(
        name="go2rtc",
        title="go2rtc",
        description="Enables live streaming and relaying of video streams.",
        tags=("protocol",),
        category="featured",
        domains=(),
        required_binaries=("go2rtc",),
        yaml_template=(
            "go2rtc:\n"
            "  streams:\n"
            "    camera_1:\n"
            "      - rtsp://user:pass@192.168.1.10:554/Streaming/Channels/101/\n"
        ),
    ),
    ComponentMetadata(
        name="gotify",
        title="Gotify",
        description="Sends notifications to a Gotify server when a recording starts.",
        tags=("notification",),
        category=None,
        domains=(),
        yaml_template=(
            "gotify:\n"
            "  url: http://127.0.0.1:8080\n"
            "  token: !secret gotify_token\n"
            "  cameras:\n"
            "    camera_1: {}\n"
        ),
    ),
    ComponentMetadata(
        name="gstreamer",
        title="GStreamer",
        description=(
            "Links media processing systems for complex workflows using "
            "GStreamer pipelines."
        ),
        tags=("camera",),
        category="choose_one",
        domains=("camera",),
        required_packages=("gi",),
        required_binaries=("ffprobe",),
        yaml_template=(
            "gstreamer:\n"
            "  camera:\n"
            "    camera_1:\n"
            "      name: Camera 1\n"
            "      host: 192.168.1.10\n"
            "      port: 554\n"
            "      path: /Streaming/Channels/101/\n"
        ),
    ),
    ComponentMetadata(
        name="hailo",
        title="Hailo-8",
        description=(
            "Enables high-performance object detection on edge devices using "
            "Hailo AI processors."
        ),
        tags=("object_detector",),
        category=None,
        domains=("object_detector",),
        required_packages=("hailo_platform",),
        required_binaries=("hailortcli",),
        platforms=("linux",),
        yaml_template=(
            "hailo:\n"
            "  object_detector:\n"
            "    cameras:\n"
            "      camera_1:\n"
            "        fps: 1\n"
        ),
    ),
    ComponentMetadata(
        name="logger",
        title="Logger",
        description="Provides detailed and flexible logging control for TNS.",
        tags=("system",),
        category=None,
        domains=(),
        yaml_template="logger:\n  default_level: info\n",
    ),
    ComponentMetadata(
        name="mog2",
        title="MOG2",
        description=(
            "Detects motion using the MOG2 background subtraction algorithm "
            "from OpenCV."
        ),
        tags=("motion_detector",),
        category=None,
        domains=("motion_detector",),
        yaml_template=(
            "mog2:\n  motion_detector:\n    cameras:\n      camera_1:\n        fps: 1\n"
        ),
    ),
    ComponentMetadata(
        name="mqtt",
        title="MQTT",
        description=(
            "Enables lightweight publish-subscribe messaging for device "
            "communication using MQTT."
        ),
        tags=("protocol", "motion_detector"),
        category=None,
        domains=("motion_detector",),
        required_packages=("paho",),
        yaml_template=(
            "mqtt:\n"
            "  broker: 127.0.0.1\n"
            "  port: 1883\n"
            "  username: !secret mqtt_user\n"
            "  password: !secret mqtt_pass\n"
        ),
    ),
    ComponentMetadata(
        name="nvr",
        title="NVR",
        description=(
            "It is required that you use the NVR, without it TNS won't "
            "really do anything."
        ),
        tags=("nvr",),
        category="required",
        domains=("nvr",),
        yaml_template="nvr:\n  camera_1: {}\n",
    ),
    ComponentMetadata(
        name="onvif",
        title="ONVIF",
        description="Control and configure ONVIF compatible cameras directly from TNS.",
        tags=("protocol",),
        category="new",
        domains=(),
        required_packages=("onvif", "zeep"),
        yaml_template=(
            "onvif:\n"
            "  cameras:\n"
            "    camera_1:\n"
            "      port: 80\n"
            "      username: !secret onvif_user\n"
            "      password: !secret onvif_pass\n"
        ),
    ),
    ComponentMetadata(
        name="storage",
        title="Storage",
        description=(
            "Manages TNS's database and file storage, organizing recordings "
            "and snapshots efficiently."
        ),
        tags=("system",),
        category="featured",
        domains=(),
        yaml_template="storage: {}\n",
    ),
    ComponentMetadata(
        name="telegram",
        title="Telegram",
        description=(
            "Controls ONVIF PTZ cameras and sends notifications through Telegram."
        ),
        tags=("notification",),
        category=None,
        domains=(),
        required_packages=("telegram",),
        yaml_template=(
            "telegram:\n"
            "  telegram_bot_token: !secret telegram_bot_token\n"
            "  telegram_chat_ids:\n"
            "    - 123456789\n"
        ),
    ),
    ComponentMetadata(
        name="webhook",
        title="Webhook",
        description="Sends webhooks to external services when specific events occur.",
        tags=("notification",),
        category=None,
        domains=(),
        yaml_template=(
            "webhook:\n"
            "  cool_hook:\n"
            "    trigger:\n"
            "      event: camera_1/motion_detected\n"
            "    url: http://example.com/webhook\n"
        ),
    ),
    ComponentMetadata(
        name="webserver",
        title="Webserver",
        description=(
            "Serves the TNS web UI for managing and interacting with your "
            "instance via browser."
        ),
        tags=("system",),
        category=None,
        domains=(),
        yaml_template="webserver:\n  port: 8888\n",
    ),
    ComponentMetadata(
        name="yolo",
        title="Ultralytics YOLO",
        description=(
            "Supports object detection using Ultralytics YOLO models from "
            "v3 to the latest versions."
        ),
        tags=("object_detector",),
        category=None,
        domains=("object_detector",),
        required_packages=("ultralytics",),
        yaml_template=(
            "yolo:\n"
            "  object_detector:\n"
            "    model_path: yolov8n.pt\n"
            "    cameras:\n"
            "      camera_1:\n"
            "        fps: 1\n"
        ),
    ),
)

COMPONENT_REGISTRY: dict[str, ComponentMetadata] = {
    item.name: item for item in _REGISTRY_ITEMS
}


def _normalized_platform() -> str:
    """Return canonical platform name for dependency matching."""
    if sys.platform == "win32":
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    if sys.platform == "darwin":
        return "macos"
    return sys.platform


def _is_package_available(package_name: str) -> bool:
    """Check package availability without importing the module."""
    if package_name in sys.modules and sys.modules[package_name] is None:
        return False
    try:
        return importlib.util.find_spec(package_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _find_binary(binary_name: str) -> str | None:
    """Locate a required native binary using TNS platform helpers."""
    if binary_name == "ffmpeg":
        return find_ffmpeg_binary()
    if binary_name == "ffprobe":
        return find_ffprobe_binary()
    if binary_name == "go2rtc":
        return find_go2rtc_binary()
    if binary_name.lower() == "mp4box":
        return find_mp4box_binary()
    return shutil.which(binary_name)


def probe_component_dependencies(meta: ComponentMetadata) -> dict[str, Any]:
    """Probe platform, Python package, and binary dependencies for a component."""
    current_platform = _normalized_platform()
    platform_supported = current_platform in meta.platforms
    missing_packages = [
        pkg for pkg in meta.required_packages if not _is_package_available(pkg)
    ]
    missing_binaries = [
        binary for binary in meta.required_binaries if _find_binary(binary) is None
    ]

    notes: list[str] = []
    if not platform_supported:
        notes.append(
            f"Supported on {', '.join(meta.platforms)} (current host: "
            f"{current_platform})."
        )
    if missing_packages:
        notes.append(f"Missing Python package(s): {', '.join(missing_packages)}.")
    if missing_binaries:
        notes.append(f"Missing binary(ies): {', '.join(missing_binaries)}.")

    satisfied = platform_supported and not missing_packages and not missing_binaries
    return {
        "satisfied": satisfied,
        "missing_packages": missing_packages,
        "missing_binaries": missing_binaries,
        "platform_supported": platform_supported,
        "notes": notes,
    }


def _find_component_instance(
    vis: TNS, name: str
) -> tuple[str | None, Component | None]:
    """Return `(store_key, Component)` if component is registered in vis.data."""
    for store_key in (LOADED, LOADING, FAILED):
        comp = vis.data.get(store_key, {}).get(name)
        if isinstance(comp, Component):
            return store_key, comp
    return None, None


def get_component_live_status(vis: TNS, name: str) -> dict[str, Any]:
    """Build live status and dependency diagnostics for a single component."""
    meta = COMPONENT_REGISTRY[name]
    deps = probe_component_dependencies(meta)
    config = getattr(vis, "config", {}) or {}
    configured = any(key.split(" ")[0] == name for key in config) or name in (
        CORE_COMPONENTS | DEFAULT_COMPONENTS
    )

    store_key, comp = _find_component_instance(vis, name)
    if comp is not None:
        status_dict = comp.as_status_dict()
        raw_state: str | None = status_dict["state"]
        errors: list[dict[str, Any]] = json_safe(status_dict["errors"])
        validation_error: str | None = status_dict["validation_error"]
        domain_entries: list[dict[str, Any]] = json_safe(status_dict["domains"])
    else:
        raw_state = None
        errors = []
        validation_error = None
        domain_entries = json_safe(
            [entry.as_dict() for entry in vis.domain_registry.get_by_component(name)]
        )

    if store_key == FAILED:
        has_import_error = any(
            err.get("source") == ComponentErrorSource.IMPORT.value for err in errors
        )
        if has_import_error and not deps["satisfied"]:
            state = "missing_dependency"
        else:
            state = "failed"
    elif store_key in (LOADED, LOADING):
        state = "loaded"
    elif not deps["satisfied"]:
        state = "missing_dependency"
    else:
        state = "disabled"

    return {
        "name": meta.name,
        "title": meta.title,
        "description": meta.description,
        "tags": list(meta.tags),
        "category": meta.category,
        "domains": list(meta.domains),
        "internal": meta.internal,
        "configured": configured,
        "state": state,
        "raw_state": raw_state,
        "errors": errors,
        "validation_error": validation_error,
        "domain_entries": domain_entries,
        "dependencies": deps,
        "yaml_template": meta.yaml_template,
    }


def list_components(
    vis: TNS, *, include_internal: bool = False
) -> list[dict[str, Any]]:
    """Return live status entries for all registered components."""
    return [
        get_component_live_status(vis, name)
        for name, meta in COMPONENT_REGISTRY.items()
        if include_internal or not meta.internal
    ]


def get_component_detail(vis: TNS, name: str) -> dict[str, Any]:
    """Return live status, dependencies, and serialized schema for a component."""
    status = get_component_live_status(vis, name)
    schema = serialize_component_schema(name)
    return {
        **status,
        "schema": schema,
    }
