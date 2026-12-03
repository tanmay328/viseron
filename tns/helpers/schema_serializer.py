"""Runtime schema serializer for TNS component configurations.

Adapts Voluptuous and Pydantic schema conversion into JSON-safe option trees
without importing build-time documentation scripts or optional third-party
dependencies.
"""

from __future__ import annotations

import importlib
import logging
import math
import types
from collections.abc import Callable, Mapping
from enum import Enum
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import annotated_types
import typing_extensions
import voluptuous as vol
from pydantic import BaseModel, RootModel, SecretStr
from pydantic.fields import FieldInfo

from tns.config import UNSUPPORTED
from tns.helpers.config_model import MapKey, deprecation_warning
from tns.helpers.config_types import OneOf
from tns.helpers.validators import (
    UNDEFINED,
    CameraIdentifier,
    CoerceNoneToDict,
    CronExpression,
    Deprecated,
    Maybe,
    PathExists,
    Slug,
    StringKey,
    Timezone,
    Url,
    jinja2_template,
)
from tns.tns_types import SupportedDomains

LOGGER = logging.getLogger(__name__)

TYPES_MAP: dict[type[Any], str] = {
    int: "integer",
    str: "string",
    SecretStr: "string",
    float: "float",
    bool: "boolean",
    list: "list",
    bytes: "bytes",
}

_SUPPORTED_DOMAINS: frozenset[str] = frozenset(
    typing_extensions.get_args(SupportedDomains)
)
_DICT_TYPE_ARG_COUNT = 2


def json_safe(value: Any) -> Any:
    """Recursively convert values into JSON-serializable primitives."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, str):
        return value
    if value is UNDEFINED or isinstance(value, UNDEFINED):
        return None
    if isinstance(value, SecretStr):
        return None
    if isinstance(value, Enum):
        return json_safe(value.value)
    if isinstance(value, BaseModel):
        return json_safe(value.model_dump())
    if isinstance(value, Mapping):
        return {str(json_safe(k)): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [json_safe(item) for item in value]
    return str(value)


def _recurse_options(options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten nested select options."""
    flattened: list[dict[str, Any]] = []
    for option in options:
        if "options" in option:
            flattened.extend(_recurse_options(option["options"]))
        else:
            flattened.append(option)
    return flattened


def _is_placeholder_domain_map(schema: Mapping[Any, Any]) -> bool:
    """Return True if schema is the `{str: object}` placeholder map."""
    if len(schema) != 1:
        return False
    key, value = next(iter(schema.items()))
    return key is str and value is object


def _convert_mapping(
    schema: Mapping[Any, Any],
    custom_convert: Callable[[Any], Any] | None = None,
) -> list[dict[str, Any]]:
    """Convert a Voluptuous mapping schema into option entries."""
    if _is_placeholder_domain_map(schema):
        return []

    entries: list[dict[str, Any]] = []
    for key, value in schema.items():
        description = getattr(key, "description", None)
        pkey = key.schema if isinstance(key, vol.Marker) else key

        pval = convert(value, custom_convert=custom_convert)
        if isinstance(pval, list):
            pval = {"type": "map", "value": pval}
        elif not isinstance(pval, dict):
            pval = {"type": "string", "value": repr(pval)}

        if not isinstance(pkey, str) or isinstance(key, Deprecated):
            pval["name"] = convert(key, custom_convert=custom_convert)
        else:
            pval["name"] = pkey
        pval["description"] = description

        if isinstance(key, (vol.Required, vol.Optional, Deprecated)):
            pval[key.__class__.__name__.lower()] = True

            if key.default is not vol.UNDEFINED and key.default is not UNDEFINED:
                try:
                    raw_default = (
                        key.default() if callable(key.default) else key.default
                    )
                except Exception:  # pylint: disable=broad-except # noqa: BLE001
                    raw_default = None
                pval["default"] = json_safe(raw_default)
            else:
                pval["default"] = None
            pval["description"] = description

        entries.append(pval)

    return entries


def _convert_composite(
    schema: Any, custom_convert: Callable[[Any], Any] | None = None
) -> Any:
    """Convert composite Voluptuous validators."""
    if isinstance(schema, Maybe):
        maybe_vals: list[dict[str, Any]] = []
        for validator in schema.validators:
            if validator is None or validator is UNDEFINED:
                continue
            maybe_vals.append(convert(validator, custom_convert=custom_convert))
        options = _recurse_options(maybe_vals)
        if len(options) == 1:
            return options[0]
        return {"type": "select", "options": options}

    if isinstance(schema, vol.Any):
        any_vals = [
            convert(validator, custom_convert=custom_convert)
            for validator in schema.validators
        ]
        return {"type": "select", "options": _recurse_options(any_vals)}

    if isinstance(schema, vol.All):
        val_list: list[Any] = []
        val_dict: dict[str, Any] = {}
        for validator in schema.validators:
            if isinstance(validator, CoerceNoneToDict):
                continue

            converted_part = convert(validator, custom_convert=custom_convert)
            if isinstance(converted_part, list):
                val_list.extend(converted_part)
            elif isinstance(converted_part, dict):
                val_dict.update(converted_part)

        if val_list:
            return val_list
        return val_dict

    if isinstance(schema, vol.In):
        return {
            "type": "select",
            "options": [
                convert(item, custom_convert=custom_convert)
                for item in schema.container
            ],
        }

    if isinstance(schema, list):
        return {
            "type": "list",
            "values": [convert(item, custom_convert=custom_convert) for item in schema],
        }

    return UNSUPPORTED


def _convert_leaf(schema: Any) -> dict[str, Any]:
    """Convert scalar, constraint, or custom Voluptuous leaf validators."""
    if isinstance(schema, (vol.Clamp, vol.Range)):
        bounds: dict[str, Any] = {}
        if schema.min is not None:
            bounds["valueMin"] = json_safe(schema.min)
        if schema.max is not None:
            bounds["valueMax"] = json_safe(schema.max)
        return bounds

    if isinstance(schema, vol.Length):
        length_bounds: dict[str, Any] = {}
        if schema.min is not None:
            length_bounds["lengthMin"] = json_safe(schema.min)
        if schema.max is not None:
            length_bounds["lengthMax"] = json_safe(schema.max)
        return length_bounds

    if isinstance(schema, vol.Datetime):
        return {"type": "datetime", "format": schema.format}

    if schema in (vol.Lower, vol.Upper, vol.Capitalize, vol.Title, vol.Strip):
        return {schema.__name__.lower(): True}

    if schema in (vol.Email, vol.FqdnUrl):
        return {"format": schema.__name__.lower()}

    if isinstance(schema, Url):
        return {"type": "string", "format": schema.__class__.__name__.lower()}

    if isinstance(schema, PathExists):
        return {"type": "string", "format": "file path"}

    if isinstance(schema, vol.Coerce):
        schema = schema.type

    if schema is dict:
        return {"type": "map", "value": []}

    try:
        if schema in TYPES_MAP:
            return {"type": TYPES_MAP[schema]}
    except TypeError as error:
        if "unhashable type" not in str(error):
            raise

    if isinstance(schema, (str, int, float, bool)):
        return {"type": "constant", "value": json_safe(schema)}

    if schema is None:
        return {"type": "none", "value": "null"}

    if isinstance(schema, CameraIdentifier):
        return {"type": "CAMERA_IDENTIFIER"}

    if isinstance(schema, (Slug, StringKey, CronExpression, Timezone)):
        return {"type": "string"}

    if isinstance(schema, Deprecated):
        return {
            "type": "deprecated",
            "name": schema.key,
            "value": schema.message,
        }

    if schema == jinja2_template:  # pylint: disable=comparison-with-callable
        return {"type": "jinja2_template", "value": "jinja2_template"}

    return {"type": "string", "value": repr(schema)}


def convert(schema: Any, custom_convert: Callable[[Any], Any] | None = None) -> Any:
    """Convert a Voluptuous schema to a JSON-safe option list or dict."""
    if isinstance(schema, vol.Schema):
        schema = schema.schema

    if custom_convert:
        val = custom_convert(schema)
        if val is not UNSUPPORTED:
            return val

    if isinstance(schema, Mapping):
        return _convert_mapping(schema, custom_convert=custom_convert)

    composite = _convert_composite(schema, custom_convert=custom_convert)
    if composite is not UNSUPPORTED:
        return composite

    return _convert_leaf(schema)


def convert_model(model: type[BaseModel]) -> list[dict[str, Any]]:
    """Convert a Pydantic config model to an option list."""
    if issubclass(model, RootModel):
        root = model.model_fields["root"]
        converted = _convert_type(root.annotation, root.metadata)
        if not isinstance(converted, list):
            return [{"type": "map", "value": [], "name": model.__name__}]
        return converted
    return _convert_fields(model)


def _convert_fields(model: type[BaseModel]) -> list[dict[str, Any]]:
    """Return one option entry per field of a Pydantic model."""
    entries: list[dict[str, Any]] = []
    for name, field in model.model_fields.items():
        key = field.alias or name
        entry = _as_entry(_convert_type(field.annotation, field.metadata))

        if field.deprecated:
            entry["name"] = {
                "type": "deprecated",
                "name": key,
                "value": _deprecation_message(key, field),
            }
        else:
            entry["name"] = key
        entry["description"] = field.description

        if field.deprecated:
            entry["deprecated"] = True
        elif field.is_required():
            entry["required"] = True
        else:
            entry["optional"] = True
        entry["default"] = _default(field)
        entries.append(entry)
    return entries


def _deprecation_message(key: str, field: FieldInfo) -> str | None:
    """Return deprecation message for a model field."""
    if isinstance(field.deprecated, bool):
        return deprecation_warning(key, field)
    return field.deprecation_message


def _default(field: FieldInfo) -> Any:
    """Return JSON-safe default value for a Pydantic field."""
    if field.is_required():
        return None
    default = field.get_default(call_default_factory=True)
    if isinstance(default, (BaseModel, UNDEFINED, SecretStr)):
        return None
    return json_safe(default)


def _as_entry(converted: dict[str, Any] | list[dict[str, Any]]) -> dict[str, Any]:
    """Wrap a list of entries in a map entry."""
    if isinstance(converted, list):
        return {"type": "map", "value": converted}
    return converted


def _unwrap(annotation: Any, metadata: Any = ()) -> tuple[Any, list[Any]]:
    """Split an annotation into its base type and collected Annotated metadata."""
    collected = list(metadata)
    while get_origin(annotation) is Annotated:
        annotation, *inner = get_args(annotation)
        collected = [*inner, *collected]
    return annotation, collected


def _convert_type(
    annotation: Any, metadata: Any = ()
) -> dict[str, Any] | list[dict[str, Any]]:
    """Convert a type annotation to an option fragment or list of entries."""
    base, collected = _unwrap(annotation, metadata)
    converted = {} if base is Any else _convert_base(base)
    if isinstance(converted, list):
        return converted
    for item in collected:
        converted.update(_fragment(item))
    if not converted:
        return {"type": "string", "value": repr(annotation)}
    return converted


def _convert_base(base: Any) -> dict[str, Any] | list[dict[str, Any]]:
    """Convert an unwrapped Python type annotation."""
    origin = get_origin(base)

    if origin in (Union, types.UnionType):
        members = [member for member in get_args(base) if member is not type(None)]
        options = _flatten_options([_convert_type(member) for member in members])
        if len(options) == 1:
            return options[0]
        return {"type": "select", "options": options}

    if isinstance(base, type) and issubclass(base, BaseModel):
        return _convert_fields(base)

    if isinstance(base, type) and issubclass(base, Enum):
        return OneOf([item.value for item in base]).docs

    if origin is dict:
        args = get_args(base)
        if len(args) != _DICT_TYPE_ARG_COUNT:
            return []
        key_type, value_type = args
        if value_type is Any:
            return []
        return [_convert_map_entry(key_type, value_type)]

    if origin is list:
        args = get_args(base)
        if not args:
            return {"type": "list", "values": [{"type": "string"}]}
        return {"type": "list", "values": [_convert_type(item) for item in args]}

    if origin is Literal:
        return OneOf(get_args(base)).docs

    if base in TYPES_MAP:
        return {"type": TYPES_MAP[base]}

    return {"type": "string", "value": repr(base)}


def _convert_map_entry(key_type: Any, value_type: Any) -> dict[str, Any]:
    """Return option entry for a map with user-defined keys."""
    entry = _as_entry(_convert_type(value_type))
    entry["name"] = _convert_type(key_type)

    description = None
    flag = None
    for item in _unwrap(key_type)[1]:
        if isinstance(item, MapKey):
            description = item.description or description
            flag = item.flag or flag
    entry["description"] = description
    if flag:
        entry[flag] = True
        entry["default"] = None
    return entry


def _flatten_options(options: list[Any]) -> list[Any]:
    """Lift nested select options into a single list."""
    flattened: list[Any] = []
    for option in options:
        if isinstance(option, dict) and "options" in option:
            flattened.extend(_flatten_options(option["options"]))
        else:
            flattened.append(option)
    return flattened


def _fragment(item: Any) -> dict[str, Any]:
    """Return the option metadata fragment contributed by an annotation item."""
    docs = getattr(item, "docs", None)
    if isinstance(docs, dict):
        return json_safe(docs)
    if isinstance(item, FieldInfo):
        fragment: dict[str, Any] = {}
        for nested in item.metadata:
            fragment.update(_fragment(nested))
        return fragment
    if isinstance(item, (annotated_types.Ge, annotated_types.Gt)):
        return {
            "valueMin": json_safe(
                item.ge if isinstance(item, annotated_types.Ge) else item.gt
            )
        }
    if isinstance(item, (annotated_types.Le, annotated_types.Lt)):
        return {
            "valueMax": json_safe(
                item.le if isinstance(item, annotated_types.Le) else item.lt
            )
        }
    if isinstance(item, annotated_types.MinLen):
        return {"lengthMin": item.min_length}
    if isinstance(item, annotated_types.MaxLen):
        return {"lengthMax": item.max_length}
    return {}


def convert_schema(
    schema: Any, custom_convert: Callable[[Any], Any] | None = None
) -> Any:
    """Convert either a Pydantic model or a Voluptuous schema."""
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return convert_model(schema)
    return convert(schema, custom_convert=custom_convert)


def sort_required(config: Any) -> None:
    """Sort map values in-place so required options appear first."""
    if isinstance(config, list):
        for item in config:
            sort_required(item)
        return

    if isinstance(config, dict) and config.get("type") == "map":
        value = config.get("value")
        if isinstance(value, list):
            newlist = sorted(
                value, key=lambda d: bool(d.get("required", False)), reverse=True
            )
            config["value"] = newlist
            for item in newlist:
                sort_required(item)


def _get_custom_convert(component_name: str) -> Callable[[Any], Any] | None:
    """Load custom_convert from component config module if present."""
    try:
        config_module = importlib.import_module(
            f"tns.components.{component_name}.config"
        )
    except (ModuleNotFoundError, ImportError):
        return None
    custom_convert = getattr(config_module, "custom_convert", None)
    return custom_convert if callable(custom_convert) else None


def _merge_placeholder_domains(
    component_name: str,
    component_schema: list[dict[str, Any]],
    custom_convert: Callable[[Any], Any] | None,
) -> None:
    """Merge domain CONFIG_SCHEMA only for placeholder map nodes."""
    if not component_schema or not isinstance(component_schema[0], dict):
        return
    root_entries = component_schema[0].get("value")
    if not isinstance(root_entries, list):
        return

    for entry in root_entries:
        if not isinstance(entry, dict):
            continue
        domain_name = entry.get("name")
        if (
            entry.get("type") == "map"
            and entry.get("value") == []
            and isinstance(domain_name, str)
            and domain_name in _SUPPORTED_DOMAINS
        ):
            try:
                domain_module = importlib.import_module(
                    f"tns.components.{component_name}.{domain_name}"
                )
            except ImportError as err:
                LOGGER.debug(
                    "Skipping domain schema merge for %s.%s: %s",
                    component_name,
                    domain_name,
                    err,
                )
                continue

            domain_schema = getattr(domain_module, "CONFIG_SCHEMA", None)
            if domain_schema is not None:
                entry["value"] = convert_schema(
                    domain_schema, custom_convert=custom_convert
                )


def serialize_component_schema(component_name: str) -> list[dict[str, Any]] | None:
    """Serialize a component's CONFIG_SCHEMA into a JSON-safe option list."""
    component_module = importlib.import_module(f"tns.components.{component_name}")
    config_schema = getattr(component_module, "CONFIG_SCHEMA", None)
    if config_schema is None:
        return None

    custom_convert = _get_custom_convert(component_name)
    converted = convert_schema(config_schema, custom_convert=custom_convert)
    if not isinstance(converted, list):
        converted = [converted]

    _merge_placeholder_domains(component_name, converted, custom_convert)
    sort_required(converted)
    return json_safe(converted)
