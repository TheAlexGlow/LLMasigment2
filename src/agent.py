from src.retrieval import render, select
from src.validation import prediction


def run_agent(row, ranked, model, config, log):
    chosen = select(ranked, config.context_chars, config.top_k)
    text = "\n\n".join(map(render, chosen))
    log["context_ids"] = [block["bid"] for block in chosen]
    log["context_chars"] = len(text)
    claim = row["claim"]["text"]
    result = model.complete("verification", f"Claim: {claim}\n\n{text}", log)
    draft = prediction(result, row["instance_id"], chosen)
    log["draft"] = draft
    if config.no_self_check:
        return draft
    from src.self_check import self_check

    checked = self_check(row, draft, chosen, model, log)
    log["self_check"] = {
        "verdict_changed": draft["verdict"] != checked["verdict"],
        "ids_changed": set(draft["predicted_eids"]) != set(checked["predicted_eids"]),
        "rationale": checked["rationale_short"],
    }
    return checked
