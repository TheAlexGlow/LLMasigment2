"""Validator for the subset used in the five bundled SciAudit schemas."""

import json
import math


TYPE_CHECKS = {
    "object": lambda value: isinstance(value, dict),
    "array": lambda value: isinstance(value, list),
    "string": lambda value: isinstance(value, str),
    "number": lambda value: type(value) is int or (type(value) is float and math.isfinite(value)),
    "integer": lambda value: type(value) is int,
    "boolean": lambda value: type(value) is bool,
    "null": lambda value: value is None,
}
KNOWN = {
    "$schema", "title", "type", "oneOf", "enum", "required", "properties", "additionalProperties",
    "items", "minItems", "uniqueItems", "minLength", "minimum", "maximum",
}


def errors(schema, value, path="$"):
    unknown = schema.keys() - KNOWN
    if unknown:
        raise ValueError(f"{path}: unsupported schema keywords {sorted(unknown)}")
    if "oneOf" in schema and sum(not list(errors(option, value, path)) for option in schema["oneOf"]) != 1:
        yield f"{path}: expected exactly one matching alternative"
        return
    types = schema.get("type")
    if isinstance(types, str):
        types = [types]
    if types and not any(TYPE_CHECKS[option](value) for option in types):
        yield f"{path}: expected {' or '.join(types)}"
        return
    if "enum" in schema and value not in schema["enum"]:
        yield f"{path}: invalid value"
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                yield f"{path}: missing {key}"
        for key, item in value.items():
            if key in properties:
                yield from errors(properties[key], item, f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                yield f"{path}: unknown property {key}"
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            yield f"{path}: too few items"
        if schema.get("uniqueItems") and len({json.dumps(x, sort_keys=True) for x in value}) != len(value):
            yield f"{path}: duplicate items"
        if "items" in schema:
            for offset, item in enumerate(value):
                yield from errors(schema["items"], item, f"{path}[{offset}]")
    if isinstance(value, str) and len(value) < schema.get("minLength", 0):
        yield f"{path}: value is too short"
    if type(value) in {int, float}:
        if value < schema.get("minimum", -math.inf) or value > schema.get("maximum", math.inf):
            yield f"{path}: value outside the allowed range"
