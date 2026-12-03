"""Components discovery, diagnostics, schema, and config API handler."""

from __future__ import annotations

import dataclasses
import importlib
import io
import logging
import os
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

import voluptuous as vol
from ruamel.yaml import YAML, YAMLError
from ruamel.yaml.comments import CommentedMap, TaggedScalar
from ruamel.yaml.scalarstring import ScalarString

from tns.components.registry import (
    COMPONENT_REGISTRY,
    get_component_detail,
    list_components,
)
from tns.components.webserver.api.handlers import BaseAPIHandler
from tns.components.webserver.auth import Role
from tns.const import CONFIG_PATH, DEFAULT_COMPONENTS
from tns.helpers.config_validation import ConfigValidationError, validate_config
from tns.helpers.schema_serializer import json_safe
from tns.helpers.validators import request_argument_bool
from tns.reload import reload_config

LOGGER = logging.getLogger(__name__)

_SECRET_PREFIX = "!secret "
_DYNAMIC_ROOT_COMPONENTS = frozenset({"nvr", "webhook"})

UPDATE_COMPONENT_SCHEMA = vol.Schema(
    {
        vol.Optional("config"): vol.Any(dict, None),
        vol.Optional("yaml"): str,
        vol.Optional("enabled", default=True): bool,
        vol.Optional("reload", default=False): bool,
    }
)


def _new_rt_yaml() -> YAML:
    """Create a round-trip YAML instance preserving comments and quotes."""
    yaml_rt = YAML(typ="rt")
    yaml_rt.preserve_quotes = True
    return yaml_rt


def _sanitize_yaml_with_secrets(obj: Any) -> Any:
    """Convert ruamel.yaml objects to JSON-safe Python objects keeping !secret tags."""
    if isinstance(obj, TaggedScalar):
        tag = getattr(obj, "tag", None)
        tag_value = getattr(tag, "value", None) or str(tag or "")
        if tag_value == "!secret":
            return f"!secret {obj.value}"
        return f"{tag_value} {obj.value}".strip()
    if isinstance(obj, ScalarString):
        return str(obj)
    if isinstance(obj, Mapping):
        return {
            str(key): _sanitize_yaml_with_secrets(value) for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [_sanitize_yaml_with_secrets(item) for item in obj]
    if hasattr(obj, "value") and not isinstance(
        obj, (str, int, float, bool, type(None))
    ):
        return str(obj.value)
    return json_safe(obj)


def _restore_secret_tags(obj: Any) -> Any:
    """Convert `'!secret <key>'` strings back into ruamel.yaml TaggedScalar nodes."""
    if isinstance(obj, str) and obj.startswith(_SECRET_PREFIX):
        secret_key = obj[len(_SECRET_PREFIX) :].strip()
        if secret_key:
            return TaggedScalar(value=secret_key, style=None, tag="!secret")
        return obj
    if isinstance(obj, Mapping):
        commented = CommentedMap()
        for key, value in obj.items():
            commented[key] = _restore_secret_tags(value)
        return commented
    if isinstance(obj, list):
        return [_restore_secret_tags(item) for item in obj]
    return obj


def _load_secrets_near_config(config_path: str) -> dict[str, Any]:
    """Load secrets.yaml located next to config_path if present."""
    secrets_path = os.path.join(os.path.dirname(config_path), "secrets.yaml")
    if not os.path.isfile(secrets_path):
        return {}
    try:
        yaml_safe = YAML(typ="safe", pure=True)
        with open(secrets_path, encoding="utf-8") as secrets_file:
            loaded = yaml_safe.load(secrets_file)
            return loaded if isinstance(loaded, dict) else {}
    except (OSError, YAMLError):
        return {}


def _resolve_for_validation(obj: Any, secrets: dict[str, Any]) -> Any:
    """Convert ruamel.yaml / secret nodes into plain Python data for validation."""
    if isinstance(obj, TaggedScalar):
        tag = getattr(obj, "tag", None)
        tag_value = getattr(tag, "value", None) or str(tag or "")
        if tag_value == "!secret":
            if obj.value in secrets:
                return secrets[obj.value]
            return f"!secret {obj.value}"
        return str(obj.value)
    if isinstance(obj, str) and obj.startswith(_SECRET_PREFIX):
        secret_key = obj[len(_SECRET_PREFIX) :].strip()
        if secret_key in secrets:
            return secrets[secret_key]
        return obj
    if isinstance(obj, ScalarString):
        return str(obj)
    if isinstance(obj, Mapping):
        return {
            key: _resolve_for_validation(value, secrets) for key, value in obj.items()
        }
    if isinstance(obj, list):
        return [_resolve_for_validation(item, secrets) for item in obj]
    return obj


def _dump_yaml_snippet(component_name: str, raw_section: Any) -> str:
    """Serialize a component YAML section preserving comments and !secret tags."""
    if raw_section is None:
        return f"{component_name}:\n"
    buf = io.StringIO()
    _new_rt_yaml().dump({component_name: raw_section}, buf)
    return buf.getvalue()


def _format_error_reason(message: str) -> str:
    """Normalize an error string so Tornado HTTP reason headers stay valid."""
    return message.replace("\r", " ").replace("\n", "; ").strip()


def _validate_component_payload(
    component_name: str,
    validation_payload: Any,
) -> None:
    """Validate component configuration against its CONFIG_SCHEMA."""
    component_module = importlib.import_module(f"tns.components.{component_name}")
    config_schema = getattr(component_module, "CONFIG_SCHEMA", None)
    validated: Any = {component_name: validation_payload}
    if config_schema is not None:
        validated = validate_config(config_schema, {component_name: validation_payload})

    if component_name in ("ffmpeg", "gstreamer"):
        comp_cfg = (
            validated.get(component_name, {}) if isinstance(validated, Mapping) else {}
        )
        cameras = comp_cfg.get("camera") if isinstance(comp_cfg, Mapping) else None
        if isinstance(cameras, Mapping):
            camera_module = importlib.import_module(
                f"tns.components.{component_name}.camera"
            )
            camera_schema = getattr(camera_module, "CONFIG_SCHEMA", None)
            if camera_schema is not None:
                for camera_id, camera_cfg in cameras.items():
                    validate_config(camera_schema, {camera_id: camera_cfg})


class ComponentsAPIHandler(BaseAPIHandler):
    """Handler for API calls inspecting and configuring TNS components."""

    routes = [
        {
            "requires_role": [Role.ADMIN],
            "path_pattern": r"/components",
            "supported_methods": ["GET"],
            "method": "get_components",
            "request_arguments_schema": vol.Schema(
                {
                    vol.Optional("include_internal", default=False): (
                        request_argument_bool
                    )
                }
            ),
        },
        {
            "requires_role": [Role.ADMIN],
            "path_pattern": r"/components/(?P<component_name>[a-z0-9_]+)",
            "supported_methods": ["GET"],
            "method": "get_component",
        },
        {
            "requires_role": [Role.ADMIN],
            "path_pattern": r"/components/(?P<component_name>[a-z0-9_]+)",
            "supported_methods": ["PUT"],
            "method": "update_component",
            "json_body_schema": UPDATE_COMPONENT_SCHEMA,
        },
        {
            "requires_role": [Role.ADMIN],
            "path_pattern": r"/components/(?P<component_name>[a-z0-9_]+)/config",
            "supported_methods": ["POST"],
            "method": "update_component",
            "json_body_schema": UPDATE_COMPONENT_SCHEMA,
        },
    ]

    async def get_components(self) -> None:
        """Return live status and metadata for registered components."""
        include_internal = bool(self.request_arguments.get("include_internal", False))
        components = await self.run_in_executor(
            lambda: list_components(self._vis, include_internal=include_internal)
        )
        await self.response_success(response={"components": components})

    async def get_component(self, component_name: str) -> None:
        """Return detailed metadata, schema, status, and config for a component."""
        if component_name not in COMPONENT_REGISTRY:
            self.response_error(
                HTTPStatus.NOT_FOUND,
                reason=f"Unknown component '{component_name}'",
            )
            return

        def _load_detail() -> dict[str, Any]:
            detail = get_component_detail(self._vis, component_name)
            config_value: Any = {}
            yaml_snippet = detail["yaml_template"]

            if os.path.isfile(CONFIG_PATH):
                with open(CONFIG_PATH, encoding="utf-8") as config_file:
                    raw_doc = _new_rt_yaml().load(config_file)
                if isinstance(raw_doc, Mapping) and component_name in raw_doc:
                    raw_section = raw_doc[component_name]
                    config_value = (
                        {}
                        if raw_section is None
                        else _sanitize_yaml_with_secrets(raw_section)
                    )
                    yaml_snippet = _dump_yaml_snippet(component_name, raw_section)
            else:
                vis_config = getattr(self._vis, "config", {}) or {}
                if component_name in vis_config:
                    raw_vis_section = vis_config[component_name]
                    config_value = (
                        {}
                        if raw_vis_section is None
                        else _sanitize_yaml_with_secrets(raw_vis_section)
                    )

            return {
                **detail,
                "config": config_value,
                "yaml_snippet": yaml_snippet,
            }

        detail = await self.run_in_executor(_load_detail)
        await self.response_success(response=detail)

    def _parse_yaml_section(self, component_name: str, yaml_text: str) -> Any:
        """Parse component YAML snippet, unwrapping optional `<component_name>:`."""
        parsed = _new_rt_yaml().load(yaml_text)
        if parsed is None:
            return CommentedMap()
        if not isinstance(parsed, Mapping):
            raise TypeError("Component YAML payload must be a mapping or empty")

        if len(parsed) == 1 and component_name in parsed:
            inner = parsed[component_name]
            unwrapped = CommentedMap() if inner is None else inner
            if component_name in _DYNAMIC_ROOT_COMPONENTS:
                secrets = _load_secrets_near_config(CONFIG_PATH)
                try:
                    _validate_component_payload(
                        component_name,
                        _resolve_for_validation(unwrapped, secrets),
                    )
                except ConfigValidationError:
                    return parsed
            return unwrapped

        return parsed

    def _persist_component_config(
        self,
        component_name: str,
        *,
        enabled: bool,
        section_for_disk: Any,
    ) -> None:
        """Persist updated component configuration to CONFIG_PATH."""
        config_dir = os.path.dirname(CONFIG_PATH)
        if config_dir:
            os.makedirs(config_dir, exist_ok=True)

        yaml_rt = _new_rt_yaml()
        if os.path.isfile(CONFIG_PATH):
            with open(CONFIG_PATH, encoding="utf-8") as config_file:
                doc = yaml_rt.load(config_file)
            if not isinstance(doc, Mapping):
                doc = CommentedMap()
        else:
            doc = CommentedMap()

        if not enabled:
            doc.pop(component_name, None)
        else:
            doc[component_name] = section_for_disk

        with open(CONFIG_PATH, "w", encoding="utf-8") as config_file:
            yaml_rt.dump(doc, config_file)

    async def update_component(self, component_name: str) -> None:
        """Validate, persist, and optionally reload a component configuration."""
        if component_name not in COMPONENT_REGISTRY:
            self.response_error(
                HTTPStatus.NOT_FOUND,
                reason=f"Unknown component '{component_name}'",
            )
            return

        if COMPONENT_REGISTRY[component_name].internal:
            self.response_error(
                HTTPStatus.BAD_REQUEST,
                reason=(
                    f"Component '{component_name}' is internal and cannot be configured"
                ),
            )
            return

        enabled = bool(self.json_body.get("enabled", True))
        reload_after = bool(self.json_body.get("reload", False))
        has_yaml = "yaml" in self.json_body
        has_config = "config" in self.json_body

        if enabled and not has_yaml and not has_config:
            self.response_error(
                HTTPStatus.BAD_REQUEST,
                reason=(
                    "Either 'config' or 'yaml' must be provided when enabled is true"
                ),
            )
            return

        if has_yaml and has_config and self.json_body.get("config") is not None:
            self.response_error(
                HTTPStatus.BAD_REQUEST,
                reason="Provide either 'config' or 'yaml', not both",
            )
            return

        def _validate_and_save() -> str | None:
            section_for_disk: Any = None
            if enabled:
                if has_yaml:
                    try:
                        section_for_disk = self._parse_yaml_section(
                            component_name, self.json_body["yaml"]
                        )
                    except (YAMLError, ValueError, TypeError) as err:
                        return f"Invalid YAML: {err}"
                else:
                    raw_cfg = self.json_body.get("config")
                    section_for_disk = (
                        CommentedMap()
                        if raw_cfg is None
                        else _restore_secret_tags(raw_cfg)
                    )

                secrets = _load_secrets_near_config(CONFIG_PATH)
                validation_payload = _resolve_for_validation(section_for_disk, secrets)
                try:
                    _validate_component_payload(component_name, validation_payload)
                except ConfigValidationError as err:
                    return str(err)

            self._persist_component_config(
                component_name,
                enabled=enabled,
                section_for_disk=section_for_disk,
            )
            return None

        error_message = await self.run_in_executor(_validate_and_save)
        if error_message is not None:
            self.response_error(
                HTTPStatus.BAD_REQUEST,
                reason=_format_error_reason(error_message),
            )
            return

        if reload_after:
            reload_result = await self.run_in_executor(reload_config, self._vis)
            errors = json_safe(
                [dataclasses.asdict(err) for err in reload_result.errors]
            )
            if not reload_result.success:
                err_text = (
                    "; ".join(err.get("message", "") for err in errors)
                    or "Config reload failed"
                )
                await self.response_success(
                    status=HTTPStatus.BAD_REQUEST,
                    response={
                        "status": HTTPStatus.BAD_REQUEST,
                        "success": False,
                        "restart_required": reload_result.restart_required,
                        "errors": errors,
                        "error": err_text,
                    },
                )
                return

            await self.response_success(
                response={
                    "success": True,
                    "component": component_name,
                    "enabled": enabled,
                    "restart_required": reload_result.restart_required,
                    "errors": errors,
                }
            )
            return

        await self.response_success(
            response={
                "success": True,
                "component": component_name,
                "enabled": enabled,
                "restart_required": component_name in DEFAULT_COMPONENTS,
                "errors": [],
            }
        )
