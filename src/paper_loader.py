from functools import lru_cache
from pathlib import Path

from src.io_utils import ROOT, read_json
from src.validation import validate


@lru_cache
def load_paper(path):
    relative = Path(path)
    if relative.is_absolute():
        raise ValueError("article_path must be relative to the repository root")
    resolved = (ROOT / relative).resolve()
    if not resolved.is_relative_to(ROOT):
        raise ValueError("article_path escapes the repository root")
    paper = read_json(resolved)
    validate("paper", paper)
    return paper


def paper_for(row):
    validate("input", row)
    paper = load_paper(row["article_path"])
    if paper["paper_id"] != row["paper_id"]:
        raise ValueError(f"{row['instance_id']}: paper_id mismatch")
    return paper
