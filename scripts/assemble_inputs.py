import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io_utils import ROOT, index, read_jsonl, write_jsonl
from src.validation import validate


def main():
    parser = argparse.ArgumentParser(description="Merge participant data into the standard submission layout")
    parser.add_argument("--paper", choices=("frontierco", "btt", "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "submission")
    args = parser.parse_args()
    root = ROOT / "data" / "contributions"
    names = ("frontierco", "btt") if args.paper == "both" else (args.paper,)
    sources, inputs = [], []
    for name in names:
        sources.extend(read_jsonl(root / name / "paper_sources.jsonl"))
        claims = read_jsonl(root / name / "inputs.jsonl")
        if len(claims) < 6:
            raise ValueError(f"{name}: fewer than six claims")
        for claim in claims:
            validate("input", claim)
        inputs.extend(claims)
    index(sources, "paper_id")
    index(inputs)
    write_jsonl(args.output_dir / "paper_sources.jsonl", sources)
    write_jsonl(args.output_dir / "inputs.jsonl", inputs)
    print(f"Assembled {len(sources)} articles and {len(inputs)} claims")


if __name__ == "__main__":
    main()
