from src.retrieval import render, select
from src.validation import prediction


def baseline(row, blocks, ranked, model, config, log):
    text = "\n\n".join(map(render, blocks))
    if len(text) > config.context_chars:
        blocks = select(ranked, config.context_chars, config.top_k)
        text = "\n\n".join(map(render, blocks))
        log["context_strategy"] = "fixed_bm25"
    else:
        log["context_strategy"] = "full_article"
    log["context_ids"] = [block["bid"] for block in blocks]
    log["context_chars"] = len(text)
    result = model.complete("baseline", f"Claim: {row['claim']['text']}\n\n{text}", log)
    return prediction(result, row["instance_id"], blocks)
