import math
import re
import unicodedata
from collections import Counter


def tokens(value):
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = normalized.replace("−", "-").replace("×", "x")
    return re.findall(r"\d+(?:[.,]\d+)*%?|[^\W\d_]+[\w]*", normalized)


def render(block):
    fields = [block["bid"], block["kind"], str(block.get("page", "")),
              block.get("section", ""), block.get("label", "")]
    return " | ".join(fields) + "\n" + block["text"]


class BM25:
    def __init__(self, blocks):
        self.blocks = blocks
        self.frequencies = [
            Counter(tokens(" ".join((b.get("section", ""), b.get("label", ""), b["text"]))))
            for b in blocks
        ]
        self.lengths = [sum(counts.values()) for counts in self.frequencies]
        self.average = max(sum(self.lengths) / len(blocks), 1)
        self.document_counts = Counter(term for counts in self.frequencies for term in counts)

    def rank(self, claim):
        terms = set(tokens(claim))
        total = len(self.blocks)
        scores = []
        for offset, counts in enumerate(self.frequencies):
            norm = 1.5 * (0.25 + 0.75 * self.lengths[offset] / self.average)
            score = 0.0
            for term in sorted(terms.intersection(counts)):
                frequency = counts[term]
                matches = self.document_counts[term]
                weight = math.log1p((total - matches + 0.5) / (matches + 0.5))
                score += weight * 2.5 * frequency / (frequency + norm)
            scores.append((self.blocks[offset], score))
        return sorted(scores, key=lambda item: (-item[1], item[0]["bid"]))


def select(ranked, budget, top_k):
    blocks = []
    remaining = budget
    for block, _ in ranked:
        size = len(render(block)) + 2
        if size <= remaining:
            blocks.append(block)
            remaining -= size
            if len(blocks) == top_k:
                break
    if not blocks:
        raise ValueError("No complete evidence block fits the configured context budget")
    return blocks
