import json

from src.retrieval import render
from src.validation import prediction


CHECKLIST = """Review a proposed scientific verdict independently against these candidate blocks.
For each decisive detail match the exact method, task, dataset, subset, metric,
value, units, and direction of comparison. Check that the protocols and
aggregation match. Verify that every ID supports the inference.
Reject a repeated claim as the sole evidence if its supporting result is absent.
Use a weaker verdict when only a limited scope is supported. Preserve the verdict
when the text supports it, or revise it and explain the actual reason.
Return the complete final JSON object in the original response schema."""


def self_check(row, draft, candidates, model, log):
    previous = {key: value for key, value in draft.items() if key != "instance_id"}
    evidence = "\n\n".join(map(render, candidates))
    prompt = (
        f"{CHECKLIST}\n\nClaim: {row['claim']['text']}\n"
        f"Proposed judgment: {json.dumps(previous, ensure_ascii=False)}\n\n"
        f"Evidence candidates:\n{evidence}"
    )
    result = model.complete("self_check", prompt, log)
    return prediction(result, row["instance_id"], candidates)
