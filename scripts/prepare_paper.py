import argparse
import hashlib
import json
import re
import sys
import urllib.request
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io_utils import ROOT, index, read_json, read_jsonl
from src.validation import validate


def page_blocks(page_text, page, previous_section):
    blocks = []
    section = previous_section
    chunks = re.split(r"\n[ \t]*\n", page_text.strip())
    for chunk in chunks:
        lines = [line.rstrip() for line in chunk.splitlines() if line.strip()]
        for start in range(0, len(lines), 12):
            text = "\n".join(lines[start:start + 12])
            first = text.strip().split("\n", 1)[0].strip()
            if re.match(r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z]|References$|Appendix\b)", first):
                section = first
            label = re.match(r"^(Table|Figure)\s+\d+\b", first, re.IGNORECASE)
            value = {"kind": "text", "page": page, "section": section, "text": text}
            if label:
                value["label"] = label.group()
                value["kind"] = "caption"
            blocks.append(value)
    return blocks, section


def main():
    parser = argparse.ArgumentParser(description="Convert the official PDF into page-indexed article blocks")
    parser.add_argument("--paper", choices=("frontierco", "btt"), required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pdf", type=Path)
    source.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    contribution = ROOT / "data" / "contributions" / args.paper
    record = read_jsonl(contribution / "paper_sources.jsonl")[0]
    if args.pdf:
        pdf = args.pdf.read_bytes()
    else:
        with urllib.request.urlopen(record["pdf_url"], timeout=45) as response:
            pdf = response.read()
    source_digest = hashlib.sha256(pdf).hexdigest()
    reader = PdfReader(BytesIO(pdf))
    if len(reader.pages) != record["pdf_pages"]:
        raise ValueError(f"Expected {record['pdf_pages']} pages from {record['version']}, got {len(reader.pages)}")
    notes = read_json(contribution / "table_transcriptions.json")
    article = {
        "paper_id": record["paper_id"],
        "title": record["title"],
        "source": {"url": record["source"], "authors": record["authors"], "year": record["year"]},
        "blocks": [],
    }
    section = "Front matter"
    for page_number, page in enumerate(reader.pages, 1):
        # BTT's PDF stores the two columns in reading order. Layout mode
        # instead joins both columns on the same line and mixes the evidence.
        content = page.extract_text() if args.paper == "btt" else page.extract_text(extraction_mode="layout")
        blocks, section = page_blocks(content, page_number, section)
        if not blocks:
            raise ValueError(f"Page {page_number} has no extractable text. Inspect the PDF and supply OCR.")
        for offset, block in enumerate(blocks, 1):
            article["blocks"].append({"bid": f"p{page_number:03d}b{offset:03d}", **block})
        article["blocks"].extend(block for block in notes if block["page"] == page_number)
    index(article["blocks"], "bid")
    validate("paper", article)
    path = args.output or ROOT / "data" / "papers" / f"{args.paper}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(article, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{path} | {len(reader.pages)} pages | {len(article['blocks'])} blocks | PDF SHA-256 {source_digest}")


if __name__ == "__main__":
    main()
