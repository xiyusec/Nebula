"""Minimal JSON Schema validator for the subset used by IntentCompiler.

Supported keywords: $ref (local only), type, const, enum, allOf, anyOf, oneOf,
not, if/then/else, required, properties, additionalProperties, items,
minItems, maxItems, minLength, maxLength, pattern, minimum, maximum,
exclusiveMinimum, exclusiveMaximum, format (date-time/date).

This is deliberately small. If the `jsonschema` package is installed,
scripts/validate.py prefers it and falls back to this module.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from pathlib import Path


class SchemaError(Exception):
    pass


_TYPE_MAP = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "null": type(None),
}


def _matches_type(value, type_name):
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    expected = _TYPE_MAP.get(type_name)
    if expected is None:
        raise SchemaError(f"unsupported type: {type_name}")
    return isinstance(value, expected)


def _check_format(value, fmt, path):
    if fmt == "date-time":
        if not isinstance(value, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})",
            value,
        ):
            raise SchemaError(f"{path}: not a valid date-time: {value!r}")
        try:
            _dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise SchemaError(f"{path}: invalid date-time: {exc}") from exc
    elif fmt == "date":
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise SchemaError(f"{path}: not a valid date: {value!r}")
        try:
            _dt.date.fromisoformat(value)
        except ValueError as exc:
            raise SchemaError(f"{path}: invalid date: {exc}") from exc


class Validator:
    def __init__(self, schema: dict):
        self.root = schema

    def validate(self, instance):
        self._validate(instance, self.root, "$")

    # -- internals ---------------------------------------------------------
    def _resolve(self, ref: str):
        if ref == "#":
            return self.root
        if not ref.startswith("#/"):
            raise SchemaError(f"only local refs are supported: {ref}")
        node = self.root
        for raw in ref[2:].split("/"):
            key = raw.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, dict) or key not in node:
                raise SchemaError(f"unresolvable ref: {ref}")
            node = node[key]
        return node

    def _validate(self, value, schema, path):
        if not isinstance(schema, dict):
            raise SchemaError(f"{path}: schema must be an object")

        if "$ref" in schema:
            self._validate(value, self._resolve(schema["$ref"]), path)
            return

        if "type" in schema:
            types = schema["type"]
            if isinstance(types, str):
                types = [types]
            if not any(_matches_type(value, t) for t in types):
                raise SchemaError(
                    f"{path}: expected type {schema['type']}, got {type(value).__name__}"
                )

        if "const" in schema and value != schema["const"]:
            raise SchemaError(f"{path}: expected const {schema['const']!r}, got {value!r}")

        if "enum" in schema and value not in schema["enum"]:
            raise SchemaError(f"{path}: {value!r} not in enum {schema['enum']!r}")

        if "allOf" in schema:
            for sub in schema["allOf"]:
                self._validate(value, sub, path)

        if "anyOf" in schema:
            errors = []
            for sub in schema["anyOf"]:
                try:
                    self._validate(value, sub, path)
                    break
                except SchemaError as exc:
                    errors.append(str(exc))
            else:
                raise SchemaError(f"{path}: no anyOf branch matched ({'; '.join(errors)})")

        if "oneOf" in schema:
            matched = 0
            errors = []
            for sub in schema["oneOf"]:
                try:
                    self._validate(value, sub, path)
                    matched += 1
                except SchemaError as exc:
                    errors.append(str(exc))
            if matched != 1:
                raise SchemaError(
                    f"{path}: expected exactly one oneOf branch, matched {matched}"
                )

        if "not" in schema:
            try:
                self._validate(value, schema["not"], path)
            except SchemaError:
                pass
            else:
                raise SchemaError(f"{path}: matched forbidden 'not' schema")

        if "if" in schema:
            try:
                self._validate(value, schema["if"], path)
                branch = schema.get("then")
            except SchemaError:
                branch = schema.get("else")
            if branch is not None:
                self._validate(value, branch, path)

        if isinstance(value, dict):
            self._validate_object(value, schema, path)

        if isinstance(value, list):
            self._validate_array(value, schema, path)

        if isinstance(value, str):
            self._validate_string(value, schema, path)

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            self._validate_number(value, schema, path)

    def _validate_object(self, value, schema, path):
        for key in schema.get("required", []):
            if key not in value:
                raise SchemaError(f"{path}: missing required property {key!r}")

        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)

        for key, item in value.items():
            child = f"{path}.{key}"
            if key in properties:
                self._validate(item, properties[key], child)
            elif additional is False:
                raise SchemaError(f"{path}: unexpected property {key!r}")
            elif isinstance(additional, dict):
                self._validate(item, additional, child)

    def _validate_array(self, value, schema, path):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise SchemaError(f"{path}: expected at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SchemaError(f"{path}: expected at most {schema['maxItems']} items")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                self._validate(item, item_schema, f"{path}[{index}]")

    def _validate_string(self, value, schema, path):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise SchemaError(f"{path}: shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaError(f"{path}: longer than maxLength {schema['maxLength']}")
        if "pattern" in schema:
            try:
                matched = re.search(schema["pattern"], value)
            except re.error as exc:
                raise SchemaError(f"{path}: invalid schema pattern: {exc}") from exc
            if not matched:
                raise SchemaError(
                    f"{path}: {value!r} does not match pattern {schema['pattern']!r}"
                )
        if "format" in schema:
            _check_format(value, schema["format"], path)

    def _validate_number(self, value, schema, path):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaError(f"{path}: {value} < minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(f"{path}: {value} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
            raise SchemaError(f"{path}: {value} <= exclusiveMinimum")
        if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
            raise SchemaError(f"{path}: {value} >= exclusiveMaximum")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path):
    records = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            records.append((line_no, json.loads(line)))
        except json.JSONDecodeError as exc:
            raise SchemaError(f"{path.name}:{line_no}: invalid JSON: {exc}") from exc
    return records
