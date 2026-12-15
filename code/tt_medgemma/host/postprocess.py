"""Decoding and task scoring. Pure functions over strings so the TT path reuses them unchanged."""

import re
import string
from collections import Counter

# Verbatim from Google-Health/medgemma notebooks/evaluate_on_medqa.ipynb.
# Copyright 2026 Google LLC, licensed under the Apache License, Version 2.0.
MEDQA_ANSWER_PATTERNS = [
    r'The final answer is\s\(([A-J])\)', r'The final answer is\s\**\(([A-J])\)\**',
    r'The final answer is\s\$\\boxed{([A-J])}\$', r'Final Answer:\(([A-J])\)',
    r'Final Answer:\s\(([A-J])\)', r'Final Answer:\s\(?([A-J])',
    r'Final Answer:\s*\**\(([A-J])\)\**', r'\**Final Answer:\**\s\(([A-J])\)',
]

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def decode(processor, token_ids: list[int]) -> str:
    return processor.decode(token_ids, skip_special_tokens=True).strip()


def extract_medqa_answer(text: str) -> str | None:
    if not isinstance(text, str) or not text:
        return None
    for pat in MEDQA_ANSWER_PATTERNS:
        m = re.search(pat, text)
        if m:
            return m.group(1)
    return None


def normalize_answer(text: str) -> str:
    text = text.lower().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def is_closed(answer: str) -> bool:
    return normalize_answer(answer) in ("yes", "no")


def closed_prediction(text: str) -> str | None:
    words = normalize_answer(text).split()
    return words[0] if words and words[0] in ("yes", "no") else None


def exact_match(pred: str, gold: str) -> float:
    return float(normalize_answer(pred) == normalize_answer(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or common == 0:
        return float(p == g)
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)
