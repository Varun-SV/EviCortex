"""Deterministic answer scoring and paired statistics for the equal-budget run.

The scorer is a transparent lexical proxy, not the official LongMemEval GPT-4o
judge. It runs after generation and never feeds anything back to retrieval or
the reader. A model judge can replace it through the ``AnswerJudge`` protocol.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
import random
import re
import string
from typing import Protocol


PROXY_SCORER_LABEL = (
    "normalized gold-answer containment or token F1 >= 0.5; lexical proxy, "
    "not the official LongMemEval model judge"
)
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCTUATION = str.maketrans({character: " " for character in string.punctuation})
_REFUSAL = re.compile(
    r"\b(i\s+don'?t\s+know|i\s+do\s+not\s+know|not\s+(mentioned|provided|available|"
    r"in\s+the\s+evidence)|no\s+(information|evidence)|cannot\s+(answer|determine)|"
    r"can'?t\s+(answer|determine)|insufficient\s+(information|evidence))\b"
)


class AnswerJudge(Protocol):
    def __call__(self, *, question: str, gold: str, answer: str) -> bool: ...


def normalize_answer(text: str) -> str:
    lowered = text.casefold().replace("’", "'")
    lowered = lowered.replace("'", "")
    without_punctuation = lowered.translate(_PUNCTUATION)
    return " ".join(_ARTICLES.sub(" ", without_punctuation).split())


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL.search(answer.casefold().replace("’", "'")))


def token_f1(prediction: str, gold: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(gold).split()
    if not predicted or not expected:
        return float(predicted == expected)
    remaining = list(expected)
    overlap = 0
    for token in predicted:
        if token in remaining:
            remaining.remove(token)
            overlap += 1
    if not overlap:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2 * precision * recall / (precision + recall)


def proxy_correct(*, question: str, gold: str, answer: str) -> bool:
    """Return True when the normalized gold answer is clearly present."""

    del question  # The proxy scorer is answer-only; the signature matches AnswerJudge.
    if is_refusal(answer):
        return False
    normalized_gold = normalize_answer(gold)
    normalized_answer = normalize_answer(answer)
    if not normalized_gold:
        return False
    if f" {normalized_gold} " in f" {normalized_answer} ":
        return True
    return token_f1(answer, gold) >= 0.5


def mcnemar_exact_p(candidate_only: int, baseline_only: int) -> float:
    """Two-sided exact binomial McNemar p-value over discordant pairs."""

    discordant = candidate_only + baseline_only
    if discordant == 0:
        return 1.0
    smaller = min(candidate_only, baseline_only)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / 2**discordant
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(
    candidate: Sequence[bool],
    baseline: Sequence[bool],
    *,
    resamples: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> tuple[float, float] | None:
    """Percentile CI for mean(candidate) - mean(baseline) over paired rows."""

    if len(candidate) != len(baseline):
        raise ValueError("paired samples must have equal length")
    count = len(candidate)
    if count == 0:
        return None
    differences = [int(c) - int(b) for c, b in zip(candidate, baseline, strict=True)]
    generator = random.Random(seed)
    means = sorted(
        sum(differences[generator.randrange(count)] for _ in range(count)) / count
        for _ in range(resamples)
    )
    alpha = (1 - confidence) / 2
    low = means[int(alpha * (resamples - 1))]
    high = means[int((1 - alpha) * (resamples - 1))]
    return low, high


__all__ = [
    "AnswerJudge",
    "PROXY_SCORER_LABEL",
    "is_refusal",
    "mcnemar_exact_p",
    "normalize_answer",
    "paired_bootstrap_ci",
    "proxy_correct",
    "token_f1",
]
