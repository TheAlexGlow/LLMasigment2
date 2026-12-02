import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io_utils import index, read_jsonl
from src.paper_loader import paper_for
from src.validation import check_evidence, validate


FILES = {
    "manual": "annotation",
    "llm_raw": "prediction",
    "llm_corrected": "annotation",
    "agent_raw": "prediction",
    "agent_corrected": "annotation",
    "reviews": "review",
    "final_annotations": "annotation",
}


def main():
    parser = argparse.ArgumentParser(description="Check required team submission records")
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    directory = args.data_dir
    required = ("inputs", "paper_sources", *FILES)
    missing = [item for item in required if not (directory / f"{item}.jsonl").is_file()]
    if missing:
        raise ValueError(f"Missing submission files: {missing}")
    inputs = index(read_jsonl(directory / "inputs.jsonl"))
    papers = {key: paper_for(row) for key, row in inputs.items()}
    paper_ids = Counter(paper["paper_id"] for paper in papers.values())
    sources = index(read_jsonl(directory / "paper_sources.jsonl"), "paper_id")
    if len(paper_ids) != 2 or min(paper_ids.values()) < 6 or set(sources) != set(paper_ids):
        raise ValueError("Expected two sources and at least six claims for each article")
    kinds = {}
    for name, kind in FILES.items():
        rows = index(read_jsonl(directory / f"{name}.jsonl"))
        if rows.keys() != inputs.keys():
            raise ValueError(f"{name}: missing or extra claims")
        kinds[name] = rows
        for key, row in rows.items():
            validate(kind, row)
            for field in ("predicted_eids", "supporting_eids", "suggested_eids"):
                if field in row:
                    check_evidence(row[field], papers[key]["blocks"])
            if kind == "annotation" and row["method"] != ("final" if name == "final_annotations" else name):
                raise ValueError(f"{name}: incorrect annotation method on {key}")
            if row.get("verdict") not in {None, "insufficient"}:
                field = "supporting_eids" if kind == "annotation" else "predicted_eids"
                if not row[field]:
                    raise ValueError(f"{name}: missing evidence on {key}")
    for key in inputs:
        manual = kinds["manual"][key]
        review = kinds["reviews"][key]
        final = kinds["final_annotations"][key]
        if review["author_id"] != manual["annotator_id"] or review["reviewer_id"] == review["author_id"]:
            raise ValueError(f"{key}: independent review must be by the other participant")
        if not review["source_checked"] or final["reviewer_id"] != review["reviewer_id"]:
            raise ValueError(f"{key}: missing source check or mismatched final reviewer")
        if final["review_status"] not in {"agreed", "resolved"}:
            raise ValueError(f"{key}: final review is unresolved")
    print(f"Submission schema, completeness and evidence links passed for {len(inputs)} claims")


if __name__ == "__main__":
    main()
