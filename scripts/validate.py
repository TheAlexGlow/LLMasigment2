import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io_utils import index, read_json, read_jsonl
from src.paper_loader import paper_for
from src.validation import SCHEMAS, check_evidence, validate


def main():
    parser = argparse.ArgumentParser(description="Validate one SciAudit artifact")
    parser.add_argument("--kind", choices=SCHEMAS, required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    args = parser.parse_args()
    if args.kind == "paper":
        validate("paper", read_json(args.path))
        print("1 article validated")
        return
    rows = read_jsonl(args.path)
    if not rows:
        raise ValueError("No rows to validate")
    index(rows)
    inputs = index(read_jsonl(args.inputs)) if args.inputs else {}
    if args.kind == "prediction" and not args.inputs:
        parser.error("--inputs is required for predictions")
    for row in rows:
        validate(args.kind, row)
        if args.kind == "input":
            paper_for(row)
        elif inputs:
            paper = paper_for(inputs[row["instance_id"]])
            for field in ("predicted_eids", "supporting_eids", "suggested_eids"):
                if field in row:
                    check_evidence(row[field], paper["blocks"])
    print(f"{len(rows)} rows validated")


if __name__ == "__main__":
    main()
