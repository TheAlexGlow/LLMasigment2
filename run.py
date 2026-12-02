import argparse
import sys
from pathlib import Path

from src.agent import run_agent
from src.baseline import baseline
from src.io_utils import index, read_jsonl, write_jsonl
from src.llm import ChatModel
from src.paper_loader import paper_for
from src.retrieval import BM25


def run(config, model):
    if config.context_chars < 1 or config.top_k < 1:
        raise ValueError("Context budget and top-k must be positive")
    log_path = config.log or Path("logs") / f"{config.output.stem}.jsonl"
    if config.output.resolve() in {config.input.resolve(), log_path.resolve()}:
        raise ValueError("Input, prediction output, and log paths must be distinct")
    if log_path.resolve() == config.input.resolve():
        raise ValueError("The log must not overwrite the input")
    if config.output.exists() or log_path.exists():
        raise FileExistsError("Use fresh prediction and log paths to preserve previous runs")
    rows = read_jsonl(config.input)
    if not rows:
        raise ValueError("The input has no claims")
    index(rows)
    papers = [paper_for(row) for row in rows]
    if config.method == "agent" and not config.no_self_check:
        from src.self_check import self_check  # Verify the contribution is available before calls.

    results, logs, indexes = [], [], {}
    for row, paper in zip(rows, papers):
        blocks = paper["blocks"]
        key = row["article_path"]
        if key not in indexes:
            indexes[key] = BM25(blocks)
        ranked = indexes[key].rank(row["claim"]["text"])
        log = {
            "instance_id": row["instance_id"],
            "paper_id": paper["paper_id"],
            "method": config.method,
            "context_budget_chars": config.context_chars,
            "top_k": config.top_k,
            "article_block_count": len(blocks),
            "retrieval": [{"bid": block["bid"], "score": score} for block, score in ranked],
            "llm_calls": [],
        }
        logs.append(log)
        try:
            if config.method == "baseline":
                result = baseline(row, blocks, ranked, model, config, log)
            else:
                result = run_agent(row, ranked, model, config, log)
        except Exception as error:
            log["failure"] = {"type": type(error).__name__, "message": str(error)}
            write_jsonl(log_path, logs)
            raise
        results.append(result)
    write_jsonl(log_path, logs)
    write_jsonl(config.output, results)
    return len(results)


def main():
    parser = argparse.ArgumentParser(description="Run the SciAudit comparison")
    parser.add_argument("--method", choices=("baseline", "agent"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--context-chars", type=int, default=24000)
    parser.add_argument("--no-self-check", action="store_true")
    config = parser.parse_args()
    try:
        print(f"Predictions written: {run(config, ChatModel())}")
    except (ValueError, KeyError, OSError, ModuleNotFoundError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
