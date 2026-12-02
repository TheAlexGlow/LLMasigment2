import argparse
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.score import ratio
from src.io_utils import ROOT, index, read_jsonl, write_jsonl
from src.paper_loader import paper_for


def build(args):
    input_rows = index(read_jsonl(args.inputs))
    approvals = index(read_jsonl(args.approvals))
    if len(approvals) < 8:
        raise ValueError("Confirm at least eight distinct paraphrases before building official variants")
    variant_rows, manifest, formats = [], [], {}
    for key, approval in approvals.items():
        row = input_rows[key]
        paraphrase = approval["paraphrase"].strip()
        checker = approval["checked_by"].strip()
        if not checker or approval.get("semantic_equivalence_checked") is not True:
            raise ValueError(f"{key}: paraphrase requires a second reader's confirmation")
        if not paraphrase or paraphrase == row["claim"]["text"]:
            raise ValueError(f"{key}: paraphrase must differ from the original formulation")
        variant_id = f"{key}_paraphrase"
        variant_rows.append({**row, "instance_id": variant_id,
                             "claim": {**row["claim"], "text": paraphrase}})
        manifest.append({"source_instance_id": key, "variant_instance_id": variant_id,
                         "transformation": "claim_paraphrase",
                         "semantic_equivalence_checked": True, "checked_by": checker})
        path = row["article_path"]
        if path not in formats:
            paper = paper_for(row)
            blocks = []
            for block in paper["blocks"]:
                words = block["text"].split()
                formatted = textwrap.fill(" ".join(words), width=72, break_long_words=False,
                                          break_on_hyphens=False)
                if formatted == block["text"]:
                    formatted = " " + formatted
                if formatted.split() != words:
                    raise ValueError(f"{block['bid']}: reflow altered the content")
                blocks.append({**block, "text": formatted})
            target = args.output_dir.resolve() / "papers" / f"{paper['paper_id']}_format.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps({**paper, "blocks": blocks}, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
            formats[path] = target.relative_to(ROOT).as_posix()
        variant_id = f"{key}_format"
        variant_rows.append({**row, "instance_id": variant_id, "article_path": formats[path]})
        manifest.append({"source_instance_id": key, "variant_instance_id": variant_id,
                         "transformation": "article_format",
                         "semantic_equivalence_checked": True, "checked_by": "whitespace_invariant"})
    write_jsonl(args.output_dir / "inputs.jsonl", variant_rows)
    write_jsonl(args.output_dir / "manifest.jsonl", manifest)
    write_jsonl(args.output_dir / "original_inputs.jsonl", [input_rows[key] for key in approvals])
    print(f"Built {len(variant_rows)} variants for {len(approvals)} claims")


def compare(args):
    originals = index(read_jsonl(args.original))
    variants = index(read_jsonl(args.variants))
    gold = index(read_jsonl(args.gold))
    manifest = index(read_jsonl(args.manifest), "variant_instance_id")
    if manifest.keys() != variants.keys():
        raise ValueError("Prediction and manifest sets differ")
    grouped = {"claim_paraphrase": [], "article_format": []}
    for key, item in manifest.items():
        source = item["source_instance_id"]
        initial, changed = originals[source], variants[key]
        target = gold[source]["verdict"]
        grouped[item["transformation"]].append({
            "source": source, "variant": key, "reference": target,
            "original_verdict": initial["verdict"], "variant_verdict": changed["verdict"],
            "same_evidence": set(initial["predicted_eids"]) == set(changed["predicted_eids"]),
            "original_evidence": initial["predicted_eids"], "variant_evidence": changed["predicted_eids"],
            "original_rationale": initial["rationale_short"], "variant_rationale": changed["rationale_short"],
        })
    output = {}
    for label, rows in grouped.items():
        if len({row["source"] for row in rows}) < 8 or len(rows) != len({row["source"] for row in rows}):
            raise ValueError(f"{label}: expected one variant for each of at least eight claims")
        output[label] = {
            "verdict_stability": ratio(sum(r["original_verdict"] == r["variant_verdict"] for r in rows), len(rows)),
            "evidence_set_stability": ratio(sum(r["same_evidence"] for r in rows), len(rows)),
            "original_accuracy": ratio(sum(r["original_verdict"] == r["reference"] for r in rows), len(rows)),
            "variant_accuracy": ratio(sum(r["variant_verdict"] == r["reference"] for r in rows), len(rows)),
            "cases": rows,
        }
    if {r["source"] for r in grouped["claim_paraphrase"]} != {r["source"] for r in grouped["article_format"]}:
        raise ValueError("The two transformations must cover the same original claims")
    print(json.dumps(output, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Build or compare SciAudit robustness inputs")
    commands = parser.add_subparsers(dest="command", required=True)
    construction = commands.add_parser("build")
    construction.add_argument("--inputs", type=Path, required=True)
    construction.add_argument("--approvals", type=Path, required=True)
    construction.add_argument("--output-dir", type=Path, default=ROOT / "data" / "robustness")
    assessment = commands.add_parser("compare")
    assessment.add_argument("--original", type=Path, required=True)
    assessment.add_argument("--variants", type=Path, required=True)
    assessment.add_argument("--manifest", type=Path, required=True)
    assessment.add_argument("--gold", type=Path, required=True)
    args = parser.parse_args()
    (build if args.command == "build" else compare)(args)


if __name__ == "__main__":
    main()
