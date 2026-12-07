"""Shared reader boundary for paired, exact-budget evidence comparisons.

No dataset rows, reference answers, labels or scorer are accepted here. The
caller supplies one stateless reader and its own tokenizer and prompt renderer.
"""
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReaderProtocol:
    """One prompt rendering, token-counting, and generation policy for both sides."""

    render: Callable[[str, tuple[str, ...]], str]
    count_tokens: Callable[[str], int]
    generate: Callable[[str], str]


@dataclass(frozen=True, slots=True)
class ReaderResult:
    answer: str
    prompt_tokens: int
    evidence_indices: tuple[int, ...]


def _pack(
    reader: ReaderProtocol, question: str, passages: Sequence[str], budget: int
) -> tuple[str, int, tuple[int, ...]]:
    if isinstance(passages, (str, bytes)) or not isinstance(passages, Sequence):
        raise TypeError("passages must be a ranked sequence of strings")

    def rendered(evidence: tuple[str, ...]) -> tuple[str, int]:
        text = reader.render(question, evidence)
        if not isinstance(text, str) or not text:
            raise ValueError("the reader must render a non-empty prompt")
        count = reader.count_tokens(text)
        if type(count) is not int or count < 0:
            raise ValueError("the token counter must return a non-negative integer")
        return text, count

    text, count = rendered(())
    if count > budget:
        raise ValueError("the empty-evidence prompt exceeds the reader token budget")
    selected: tuple[str, ...] = ()
    indices: list[int] = []
    for i, passage in enumerate(passages):
        if not isinstance(passage, str):
            raise TypeError("each ranked passage must be a string")
        if not passage.strip():
            continue
        candidate_text, candidate_count = rendered((*selected, passage))
        if candidate_count <= budget:
            text, count = candidate_text, candidate_count
            selected = (*selected, passage)
            indices.append(i)
    return text, count, tuple(indices)


def read_conditions(
    reader: ReaderProtocol,
    *,
    question: str,
    conditions: Mapping[str, Sequence[str]],
    prompt_token_budget: int,
) -> dict[str, ReaderResult]:
    """Generate one answer per named evidence condition under one exact cap.

    Every condition is validated and packed before any generation starts, so a
    malformed later condition cannot leave a partially generated comparison.
    Each condition gets only its own ranked, nonblank evidence. Whole passages
    are considered in ranking order; those that do not fit are skipped.
    Passages are not truncated or combined across conditions. The renderer
    must include whatever chat formatting the supplied counter and generator
    actually use. The token budget excludes generated output.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if type(prompt_token_budget) is not int or prompt_token_budget < 1:
        raise ValueError("prompt_token_budget must be a positive integer")
    if not isinstance(conditions, Mapping) or not conditions:
        raise ValueError("conditions must be a non-empty mapping")
    for name in conditions:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("condition names must be non-empty strings")
    packed = {
        name: _pack(reader, question, evidence, prompt_token_budget)
        for name, evidence in conditions.items()
    }

    def run(text: str, count: int, indices: tuple[int, ...]) -> ReaderResult:
        answer = reader.generate(text)
        if not isinstance(answer, str):
            raise TypeError("reader output must be a string")
        return ReaderResult(answer, count, indices)

    return {name: run(*item) for name, item in packed.items()}


def read_pair(
    reader: ReaderProtocol,
    *,
    question: str,
    candidate: Sequence[str],
    baseline: Sequence[str],
    prompt_token_budget: int,
) -> tuple[ReaderResult, ReaderResult]:
    """Generate the candidate and baseline answers with one protocol and cap.

    This is the two-condition form of :func:`read_conditions`.
    """
    results = read_conditions(
        reader,
        question=question,
        conditions={"candidate": candidate, "baseline": baseline},
        prompt_token_budget=prompt_token_budget,
    )
    return results["candidate"], results["baseline"]
