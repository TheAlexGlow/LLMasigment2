from functools import lru_cache

from src.io_utils import ROOT, index, read_json

try:
    from jsonschema import Draft202012Validator
except ModuleNotFoundError:
    from src.schema_fallback import errors

    Draft202012Validator = None


SCHEMAS = {
    "paper": "paper",
    "input": "claim_input",
    "prediction": "prediction",
    "annotation": "student_annotation",
    "review": "review",
}


@lru_cache
def schema_validator(kind):
    path = ROOT / "schemas" / f"{SCHEMAS[kind]}.schema.json"
    schema = read_json(path)
    if Draft202012Validator is not None:
        validator = Draft202012Validator(schema)
        return lambda row: (error.message for error in validator.iter_errors(row))
    return lambda row: errors(schema, row)


def validate(kind, row):
    error = next(schema_validator(kind)(row), None)
    if error is not None:
        raise ValueError(f"{kind}: {error}")
    if kind == "paper":
        index(row["blocks"], "bid")


def check_evidence(ids, blocks):
    unknown = set(ids) - {block["bid"] for block in blocks}
    if unknown:
        raise ValueError(f"Evidence IDs outside permitted blocks: {sorted(unknown)}")


def prediction(result, instance_id, blocks):
    if not isinstance(result, dict):
        raise ValueError("The LLM must return a JSON object")
    if result.get("instance_id", instance_id) != instance_id:
        raise ValueError(f"Unexpected instance_id for {instance_id}")
    row = {**result, "instance_id": instance_id}
    validate("prediction", row)
    check_evidence(row["predicted_eids"], blocks)
    if row["verdict"] != "insufficient" and not row["predicted_eids"]:
        raise ValueError(f"{instance_id}: this verdict needs evidence")
    return row
