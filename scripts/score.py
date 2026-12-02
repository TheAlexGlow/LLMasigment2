import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io_utils import index, read_jsonl
from src.validation import validate


def ratio(a, b):
    return {"numerator": a, "denominator": b, "value": a / b if b else None}


def score(gold, pred, logs=None, k=5):
    verdicts, gold_labels = Counter(), Counter()
    tp = proposed = expected = correct = exact_ids = hit_at_k = 0
    cases = []
    for key, answer in gold.items():
        guess = pred[key]
        target, actual = set(answer["supporting_eids"]), set(guess["predicted_eids"])
        label_pair = (answer["verdict"], guess["verdict"])
        verdicts[label_pair] += 1
        gold_labels[label_pair[0]] += 1
        tp += len(target & actual)
        proposed += len(actual)
        expected += len(target)
        correct += label_pair[0] == label_pair[1]
        exact_ids += target == actual
        if logs is not None:
            retrieved = {candidate["bid"] for candidate in logs[key]["retrieval"][:k]}
            hit_at_k += len(target & retrieved)
        if label_pair[0] != label_pair[1] or target != actual:
            cases.append({"instance_id": key, "gold_verdict": label_pair[0], "predicted_verdict": label_pair[1],
                          "missing_ids": sorted(target - actual), "extra_ids": sorted(actual - target)})
    class_f1 = {}
    for label, count in sorted(gold_labels.items()):
        matched = verdicts[label, label]
        predicted = sum(n for (_, actual), n in verdicts.items() if actual == label)
        class_f1[label] = ratio(2 * matched, count + predicted)
    results = {
        "n": len(gold),
        "accuracy": ratio(correct, len(gold)),
        "evidence_precision_micro": ratio(tp, proposed),
        "evidence_recall_micro": ratio(tp, expected),
        "evidence_f1_micro": ratio(2 * tp, proposed + expected),
        "evidence_exact_match": ratio(exact_ids, len(gold)),
        "macro_f1_gold_classes": sum(v["value"] for v in class_f1.values()) / len(class_f1),
        "gold_distribution": dict(gold_labels),
        "confusion": {f"{a} -> {b}": n for (a, b), n in sorted(verdicts.items())},
        "cases_for_review": cases,
    }
    if logs is not None:
        results[f"retrieval_recall_at_{k}"] = ratio(hit_at_k, expected)
    return results


def correction_stats(raw, corrected):
    minutes = [row["human_minutes"] for row in corrected.values()]
    return {
        "n": len(raw),
        "verdicts_changed": sum(raw[k]["verdict"] != v["verdict"] for k, v in corrected.items()),
        "evidence_sets_changed": sum(set(raw[k]["predicted_eids"]) != set(v["supporting_eids"])
                                     for k, v in corrected.items()),
        "human_minutes_total": sum(minutes),
        "human_minutes_median": median(minutes),
    }


def main():
    parser = argparse.ArgumentParser(description="Score predictions against independent consensus")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--corrected", type=Path)
    parser.add_argument("--k", default=5, type=int)
    args = parser.parse_args()
    gold, pred = index(read_jsonl(args.gold)), index(read_jsonl(args.pred))
    if not gold or gold.keys() != pred.keys() or args.k < 1:
        raise ValueError("Use matching, nonempty gold and prediction sets and positive k")
    for row in gold.values():
        validate("annotation", row)
    for row in pred.values():
        validate("prediction", row)
    logs = index(read_jsonl(args.log)) if args.log else None
    outcome = {"overall": score(gold, pred, logs, args.k)}
    if args.inputs:
        inputs = index(read_jsonl(args.inputs))
        paper_ids = sorted({inputs[key]["paper_id"] for key in gold})
        outcome["by_paper"] = {
            paper_id: score({key: value for key, value in gold.items() if inputs[key]["paper_id"] == paper_id},
                            pred, logs, args.k)
            for paper_id in paper_ids
        }
    if args.corrected:
        corrections = index(read_jsonl(args.corrected))
        if corrections.keys() != pred.keys():
            raise ValueError("Corrected and predicted IDs differ")
        for value in corrections.values():
            validate("annotation", value)
        outcome["human_corrections"] = correction_stats(pred, corrections)
    print(json.dumps(outcome, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
