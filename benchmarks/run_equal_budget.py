"""Equal reader-budget answer evaluation: EviCortex vs. metadata-aware hybrid RAG.

Issue #8. For every selected LongMemEval case this runner

1. ingests the same label-free turn evidence into EviCortex and the diagnostic
   hybrid comparator, each in a fresh temporary store and namespace;
2. asks both for ranked evidence with the same query, ``as_of`` boundary, and
   candidate opportunity (the same retrieval budget and candidate limit);
3. adds a no-memory control (no evidence) and an oracle-evidence control (the
   annotated answer turns, used only to *select* that control's evidence);
4. passes all four ranked lists through :func:`read_conditions`, which packs
   whole passages under one exact reader-token cap and generates with one
   reader; and
5. scores the answers afterwards with a separate judge.

Reference answers and ``has_answer`` labels never reach retrieval or the reader
prompt of the two compared systems. The run is governed by a protocol file
whose SHA-256 is recorded; the held-out split only runs from a frozen protocol
whose pins match the supplied dataset and reader. See
``docs/equal-budget-protocol.md``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import platform
import sqlite3
import tempfile
import time
from typing import Any

from evicortex import Embedder, EmbeddingProfile, EviCortex

from .answer_scoring import (
    PROXY_SCORER_LABEL,
    AnswerJudge,
    is_refusal,
    mcnemar_exact_p,
    paired_bootstrap_ci,
    proxy_correct,
)
from .hybrid_baseline import DiagnosticHybridRAGBaseline
from .longmemeval import LongMemEvalCase, official_longmemeval_variant
from .run import _code_revision, _percentile
from .run_phase_c import (
    EVIDENCE_UNIT_POLICY,
    _benchmark_timestamp,
    _case_units,
    _embedder_metadata,
    _EvidenceUnit,
    _load_local_dataset,
)
from .shared_reader import ReaderProtocol, read_conditions


SCHEMA_VERSION = 1
CONDITIONS = ("evicortex", "hybrid", "no_memory", "oracle")
COMPARED = ("evicortex", "hybrid")
SPLITS = ("dev", "heldout")
CLAIM_SCOPE = (
    "Answer-level comparison at one exact reader-token input budget with a shared "
    "reader. Scores come from the named judge. No superiority claim is made unless "
    "a frozen held-out run supports it; dev results are for protocol tuning only."
)


def reader_fingerprint(identity: Mapping[str, Any]) -> str:
    """SHA-256 of the reader's full canonical identity.

    Covers everything the reader reports: model, requested and resolved
    revision, artifact digest, chat and prompt templates, decoding settings,
    dtype, device and context window. Any change gives a new fingerprint.
    """

    canonical = json.dumps(dict(identity), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class EqualBudgetProtocol:
    """Every choice that must be frozen before the held-out split is read."""

    name: str
    split_salt: str
    dev_permille: int
    reader_prompt_token_budget: int
    retrieval_budget_tokens: int
    candidate_limit: int = 40
    semantic_scan_cap: int = 4096
    minimum_semantic_score: float = 0.05
    hybrid_chunk_chars: tuple[int, int] = (192, 576)
    hybrid_chunk_overlaps: tuple[int, int] = (32, 96)
    hybrid_channel_limit: int = 80
    hybrid_candidate_limit: int = 40
    hybrid_max_exact_candidates: int = 100_000
    frozen: bool = False
    pins: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.split_salt.strip():
            raise ValueError("protocol name and split_salt must be non-empty")
        if not 1 <= self.dev_permille <= 999:
            raise ValueError("dev_permille must be between 1 and 999")
        for name in (
            "reader_prompt_token_budget",
            "retrieval_budget_tokens",
            "candidate_limit",
            "semantic_scan_cap",
            "hybrid_channel_limit",
            "hybrid_candidate_limit",
            "hybrid_max_exact_candidates",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.retrieval_budget_tokens < self.reader_prompt_token_budget:
            raise ValueError(
                "retrieval_budget_tokens must be at least the reader budget so the "
                "shared packer, not a system's own compiler, sets the final cut"
            )
        if self.frozen:
            missing = [
                key
                for key in ("dataset_logical_sha256", "reader_fingerprint", "encoder_identity")
                if not self.pins.get(key)
            ]
            if missing:
                raise ValueError(f"a frozen protocol must pin: {', '.join(missing)}")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> EqualBudgetProtocol:
        data = dict(raw)
        for key in ("hybrid_chunk_chars", "hybrid_chunk_overlaps"):
            if key in data:
                data[key] = tuple(data[key])
        data["pins"] = dict(data.get("pins") or {})
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path) -> tuple[EqualBudgetProtocol, str]:
        raw = Path(path).read_bytes()
        return cls.from_mapping(json.loads(raw)), hashlib.sha256(raw).hexdigest()

    def split_of(self, question_id: str) -> str:
        digest = hashlib.sha256(f"{self.split_salt}\0{question_id}".encode()).digest()
        return "dev" if int.from_bytes(digest[:8], "big") % 1000 < self.dev_permille else "heldout"

    def as_report(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "split_salt": self.split_salt,
            "dev_permille": self.dev_permille,
            "reader_prompt_token_budget": self.reader_prompt_token_budget,
            "retrieval_budget_tokens": self.retrieval_budget_tokens,
            "candidate_limit": self.candidate_limit,
            "semantic_scan_cap": self.semantic_scan_cap,
            "minimum_semantic_score": self.minimum_semantic_score,
            "hybrid_chunk_chars": list(self.hybrid_chunk_chars),
            "hybrid_chunk_overlaps": list(self.hybrid_chunk_overlaps),
            "hybrid_channel_limit": self.hybrid_channel_limit,
            "hybrid_candidate_limit": self.hybrid_candidate_limit,
            "hybrid_max_exact_candidates": self.hybrid_max_exact_candidates,
            "frozen": self.frozen,
            "pins": dict(self.pins),
        }


@dataclass(frozen=True, slots=True)
class _Passage:
    text: str
    session_id: str
    unit_id: str


def _passage_text(occurred_at: str | None, content: str) -> str:
    # The same date prefix is added to every condition's passages.
    return f"[{occurred_at or 'undated'}] {content}"


def _answer_unit_ids(case: LongMemEvalCase, units: Sequence[_EvidenceUnit]) -> frozenset[str]:
    """Controls and scoring only: unit IDs of turns annotated ``has_answer``."""

    found: set[str] = set()
    unit_iter = iter(units)
    for session in case.sessions:
        session_units = [next(unit_iter) for _ in range(max(1, len(session.turns)))]
        for turn, unit in zip(session.turns, session_units):
            if turn.has_answer:
                found.add(unit.unit_id)
    return frozenset(found)


def _oracle_passages(
    case: LongMemEvalCase, units: Sequence[_EvidenceUnit], *, as_of: str
) -> list[_Passage]:
    """Control only: annotated answer turns, else every turn of answer sessions.

    Only units visible at the question date are eligible, matching the
    ``occurred_at <= as_of`` boundary both retrievers apply. Both timestamps
    come from ``_benchmark_timestamp``, so string order is time order.
    """

    eligible = [unit for unit in units if unit.occurred_at <= as_of]
    answer_units = _answer_unit_ids(case, units)
    labelled = [unit for unit in eligible if unit.unit_id in answer_units]
    if not labelled:
        answer_sessions = set(case.answer_session_ids)
        labelled = [unit for unit in eligible if unit.session_id in answer_sessions]
    ordered = sorted(labelled, key=lambda unit: (unit.occurred_at, unit.turn_index))
    return [
        _Passage(_passage_text(unit.occurred_at, unit.content), unit.session_id, unit.unit_id)
        for unit in ordered
    ]


def _retrieve_case(
    case: LongMemEvalCase,
    units: Sequence[_EvidenceUnit],
    *,
    embedder: Embedder,
    protocol: EqualBudgetProtocol,
    directory: Path,
) -> dict[str, Any]:
    as_of = _benchmark_timestamp(case.question_date, field=f"question {case.question_id!r} date")
    source_to_unit = {unit.unit_id: unit for unit in units}
    candidate = EviCortex.open(
        directory / "evicortex.sqlite3",
        embedder=embedder,
        semantic_scan_cap=protocol.semantic_scan_cap,
        minimum_semantic_score=protocol.minimum_semantic_score,
    )
    hybrid: DiagnosticHybridRAGBaseline | None = None
    memory_to_unit: dict[str, _EvidenceUnit] = {}
    timings: dict[str, float] = {}
    try:
        hybrid = DiagnosticHybridRAGBaseline.open(
            directory / "hybrid.sqlite3",
            embedder=embedder,
            chunk_chars=protocol.hybrid_chunk_chars,
            chunk_overlaps=protocol.hybrid_chunk_overlaps,
            channel_limit=protocol.hybrid_channel_limit,
            candidate_limit=protocol.hybrid_candidate_limit,
            max_exact_candidates=protocol.hybrid_max_exact_candidates,
            minimum_semantic_score=protocol.minimum_semantic_score,
        )
        started = time.perf_counter()
        for unit in units:
            record = candidate.remember(
                namespace=case.namespace,
                content=unit.content,
                source=unit.unit_id,
                occurred_at=unit.occurred_at,
                recorded_at=unit.occurred_at,
                metadata={
                    "longmemeval_session_id": unit.session_id,
                    "session_date": unit.session_date,
                    "turn_index": unit.turn_index,
                    "role": unit.role,
                },
                idempotency_key=unit.unit_id,
            )
            memory_to_unit[str(record.id)] = unit
        timings["evicortex_ingest_ms"] = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        for unit in units:
            hybrid.remember(
                namespace=case.namespace,
                content=unit.content,
                source_id=unit.unit_id,
                occurred_at=unit.occurred_at,
                recorded_at=unit.occurred_at,
                session_id=unit.session_id,
                speaker=unit.role,
                metadata={"session_date": unit.session_date, "turn_index": unit.turn_index},
            )
        timings["hybrid_ingest_ms"] = (time.perf_counter() - started) * 1000

        started = time.perf_counter()
        capsule = candidate.recall(
            namespace=case.namespace,
            query=case.question,
            budget_tokens=protocol.retrieval_budget_tokens,
            as_of=as_of,
            limit=protocol.candidate_limit,
        )
        timings["evicortex_retrieval_ms"] = (time.perf_counter() - started) * 1000
        started = time.perf_counter()
        recalled = hybrid.recall(
            namespace=case.namespace,
            query=case.question,
            budget_tokens=protocol.retrieval_budget_tokens,
            as_of=as_of,
        )
        timings["hybrid_retrieval_ms"] = (time.perf_counter() - started) * 1000
    finally:
        candidate.close()
        if hybrid is not None:
            hybrid.close()

    if capsule.facts:
        raise AssertionError("no claims were ingested but recall returned facts")
    evicortex = [
        _Passage(
            _passage_text(ep.occurred_at, ep.excerpt),
            memory_to_unit[ep.memory_id].session_id,
            memory_to_unit[ep.memory_id].unit_id,
        )
        for ep in capsule.episodes
    ]
    baseline = [
        _Passage(
            _passage_text(item.occurred_at, item.content),
            source_to_unit[item.source_id].session_id,
            item.source_id,
        )
        for item in recalled.evidence
    ]
    return {
        "passages": {
            "evicortex": evicortex,
            "hybrid": baseline,
            "no_memory": [],
            "oracle": _oracle_passages(case, units, as_of=as_of),
        },
        "truncated": {
            "evicortex": sum(ep.truncated for ep in capsule.episodes),
            "hybrid": sum(item.truncated for item in recalled.evidence),
        },
        "timings": timings,
    }


def _timed(reader: ReaderProtocol, sink: list[float]) -> ReaderProtocol:
    def generate(prompt: str) -> str:
        started = time.perf_counter()
        try:
            return reader.generate(prompt)
        finally:
            sink.append((time.perf_counter() - started) * 1000)

    return ReaderProtocol(render=reader.render, count_tokens=reader.count_tokens, generate=generate)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    answerable = [row for row in rows if not row["is_abstention"]]
    turn_rows = [row for row in answerable if row["answer_turn_in_context"] is not None]
    abstentions = [row for row in rows if row["is_abstention"]]
    refused = [row for row in rows if row["refused"]]
    true_refusals = sum(row["is_abstention"] for row in refused)
    tokens = [row["prompt_tokens"] for row in rows]
    latency = [row["generation_ms"] for row in rows]
    return {
        "queries": len(rows),
        "answerable": len(answerable),
        "abstention": len(abstentions),
        "answer_accuracy": _mean([float(row["correct"]) for row in answerable]),
        "correct_with_gold_session_rate": _mean(
            [float(row["correct_with_gold_session"]) for row in answerable]
        ),
        "gold_session_in_context_rate": _mean([float(row["gold_session_in_context"]) for row in answerable]),
        "turn_annotated_answerable": len(turn_rows),
        "correct_with_answer_turn_rate": _mean(
            [float(row["correct_with_answer_turn"]) for row in turn_rows]
        ),
        "answer_turn_in_context_rate": _mean(
            [float(row["answer_turn_in_context"]) for row in turn_rows]
        ),
        "refusal_precision": true_refusals / len(refused) if refused else None,
        "refusal_recall": true_refusals / len(abstentions) if abstentions else None,
        "false_refusal_rate": _mean([float(row["refused"]) for row in answerable]),
        "prompt_tokens_mean": _mean(tokens),
        "prompt_tokens_max": max(tokens, default=0),
        "passages_in_context_mean": _mean([len(row["packed_session_ids"]) for row in rows]),
        "generation_ms_p50": _percentile(latency, 0.50),
        "generation_ms_p95": _percentile(latency, 0.95),
    }


def _paired(rows: Mapping[str, Sequence[Mapping[str, Any]]], key: str) -> dict[str, Any]:
    candidate = [
        row for row in rows["evicortex"] if not row["is_abstention"] and row[key] is not None
    ]
    baseline = [
        row for row in rows["hybrid"] if not row["is_abstention"] and row[key] is not None
    ]
    c = [bool(row[key]) for row in candidate]
    b = [bool(row[key]) for row in baseline]
    candidate_only = sum(x and not y for x, y in zip(c, b))
    baseline_only = sum(y and not x for x, y in zip(c, b))
    interval = paired_bootstrap_ci(c, b)
    return {
        "metric": key,
        "pairs": len(c),
        "difference": (sum(c) - sum(b)) / len(c) if c else None,
        "bootstrap_95ci": list(interval) if interval else None,
        "evicortex_only_correct": candidate_only,
        "hybrid_only_correct": baseline_only,
        "mcnemar_exact_p": mcnemar_exact_p(candidate_only, baseline_only),
    }


def run_equal_budget(
    dataset_path: str | Path,
    *,
    protocol: EqualBudgetProtocol,
    protocol_sha256: str,
    split: str,
    embedder: Embedder,
    reader_for_date: Callable[[str], ReaderProtocol],
    reader_identity: Mapping[str, Any],
    judge: AnswerJudge = proxy_correct,
    judge_label: str = PROXY_SCORER_LABEL,
    case_limit: int | None = None,
    include_answers: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the four reader conditions over one protocol split."""

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if getattr(embedder, "is_semantic", None) is not True or getattr(embedder, "diagnostic_only", False):
        raise ValueError("a non-diagnostic semantic embedder is required")
    loaded = _load_local_dataset(dataset_path, limit=None)
    dataset = loaded.dataset
    embedding = _embedder_metadata(embedder)
    if split == "heldout":
        if not protocol.frozen:
            raise ValueError("the held-out split requires a frozen protocol")
        expected = {
            "dataset_logical_sha256": dataset.sha256,
            "reader_fingerprint": reader_fingerprint(reader_identity),
            "encoder_identity": embedding["identity"],
        }
        mismatched = [key for key, value in expected.items() if protocol.pins.get(key) != value]
        if mismatched:
            raise ValueError(f"frozen protocol pins do not match this run: {', '.join(mismatched)}")

    selected = [case for case in dataset.cases if protocol.split_of(case.question_id) == split]
    if case_limit is not None:
        selected = selected[:case_limit]
    if not selected:
        raise ValueError("the selected split contains no cases")

    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in CONDITIONS}
    retrieval_rows: list[dict[str, Any]] = []
    budget = protocol.reader_prompt_token_budget
    profile_before = EmbeddingProfile.from_embedder(embedder)
    for position, case in enumerate(selected, start=1):
        units = _case_units(case)
        if len(units) > protocol.semantic_scan_cap:
            raise ValueError(f"semantic_scan_cap is smaller than case {case.question_id!r}")
        with tempfile.TemporaryDirectory(prefix="evicortex-equal-budget-") as directory:
            retrieved = _retrieve_case(
                case, units, embedder=embedder, protocol=protocol, directory=Path(directory)
            )
        passages: Mapping[str, list[_Passage]] = retrieved["passages"]
        generation_ms: list[float] = []
        reader = _timed(reader_for_date(case.question_date), generation_ms)
        results = read_conditions(
            reader,
            question=case.question,
            conditions={name: [p.text for p in passages[name]] for name in CONDITIONS},
            prompt_token_budget=budget,
        )
        gold = str(case.answer)
        gold_sessions = set(case.answer_session_ids)
        answer_units = _answer_unit_ids(case, units)
        for (name, result), latency in zip(results.items(), generation_ms, strict=True):
            if result.prompt_tokens > budget:
                raise AssertionError("shared reader exceeded the prompt budget")
            packed = [passages[name][i] for i in result.evidence_indices]
            packed_sessions = [passage.session_id for passage in packed]
            refused = is_refusal(result.answer)
            correct = (
                refused
                if case.is_abstention
                else bool(judge(question=case.question, gold=gold, answer=result.answer))
            )
            in_context = bool(gold_sessions.intersection(packed_sessions))
            answerable_with_turns = not case.is_abstention and bool(answer_units)
            turn_in_context = (
                any(passage.unit_id in answer_units for passage in packed)
                if answerable_with_turns
                else None
            )
            row: dict[str, Any] = {
                "question_id": case.question_id,
                "question_type": case.question_type,
                "is_abstention": case.is_abstention,
                "correct": correct,
                "refused": refused,
                "gold_session_in_context": in_context,
                "correct_with_gold_session": correct and in_context and not case.is_abstention,
                "answer_turn_in_context": turn_in_context,
                "correct_with_answer_turn": (
                    correct and bool(turn_in_context) if answerable_with_turns else None
                ),
                "prompt_tokens": result.prompt_tokens,
                "candidate_passages": len(passages[name]),
                "packed_session_ids": packed_sessions,
                "generation_ms": latency,
            }
            if include_answers:
                row["answer"] = result.answer
            rows[name].append(row)
        retrieval_rows.append(
            {
                "question_id": case.question_id,
                "units": len(units),
                "truncated_passages": retrieved["truncated"],
                **retrieved["timings"],
            }
        )
        if progress is not None:
            progress(f"{position}/{len(selected)} {case.question_id}")
    if EmbeddingProfile.from_embedder(embedder) != profile_before:
        raise ValueError("embedder identity changed during the run")

    by_type: dict[str, dict[str, Any]] = {}
    for name in CONDITIONS:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows[name]:
            grouped[row["question_type"]].append(row)
        by_type[name] = {key: _aggregate(value) for key, value in sorted(grouped.items())}

    official = official_longmemeval_variant(dataset.sha256)
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "evicortex-equal-budget-longmemeval-answers",
        "claim_scope": CLAIM_SCOPE,
        "split": split,
        "protocol": protocol.as_report(),
        "protocol_sha256": protocol_sha256,
        "dataset": {
            "official_artifact_verified": official is not None,
            "declared_variant": official,
            "logical_json_sha256": dataset.sha256,
            "source_file_sha256": loaded.source_file_sha256,
            "selected_cases": len(selected),
            "case_limit": case_limit,
        },
        "reader": dict(reader_identity),
        "reader_fingerprint": reader_fingerprint(reader_identity),
        "embedding": embedding,
        "judge": judge_label,
        "evaluation_policy": {
            "conditions": {
                "evicortex": "EviCortex capsule episodes in rank order",
                "hybrid": "metadata-aware hybrid chunk evidence in rank order",
                "no_memory": "control: no evidence, same prompt framing",
                "oracle": "control: annotated answer turns selected with labels, at or before the question date",
            },
            "evidence_unit_policy": EVIDENCE_UNIT_POLICY,
            "labels_in_compared_systems": False,
            "packing": "whole passages in rank order under one exact reader-token cap",
            "correct_with_gold_session": (
                "session-level proxy: judged correct and any turn from a gold session is "
                "in the packed context; not evidence that the context supports the answer"
            ),
            "correct_with_answer_turn": (
                "turn-level proxy: judged correct and a packed passage comes from a turn "
                "annotated has_answer (a hybrid chunk counts if it is part of that turn); "
                "only for answerable cases with turn annotations; not a span or citation "
                "judgment. Labels are read only after generation."
            ),
            "refusal": "abstention questions are correct only when the reader refuses",
            "abstention_calibration": "none; any refusal tuning belongs to the dev split",
            "superiority_claim": False,
        },
        "metrics": {name: _aggregate(rows[name]) for name in CONDITIONS},
        "metrics_by_question_type": by_type,
        "paired_evicortex_vs_hybrid": [
            _paired(rows, "correct"),
            _paired(rows, "correct_with_gold_session"),
            _paired(rows, "correct_with_answer_turn"),
        ],
        "queries": rows,
        "retrieval": retrieval_rows,
        "reproducibility": {
            "code_revision": _code_revision(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "sqlite_version": sqlite3.sqlite_version,
        },
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--case-limit", type=int)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--encoder-revision", required=True)
    parser.add_argument("--encoder-local-artifact-sha256")
    parser.add_argument("--pooling", choices=("cls", "mean", "last_token"), required=True)
    parser.add_argument("--query-prefix", required=True)
    parser.add_argument("--document-prefix", required=True)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--reader", required=True)
    parser.add_argument("--reader-revision", required=True)
    parser.add_argument("--reader-local-artifact-sha256")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--include-answers", action="store_true", help="local debugging only")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    protocol, protocol_sha256 = EqualBudgetProtocol.load(args.protocol)
    from evicortex.providers import TransformersEmbedder  # noqa: PLC0415

    from .transformers_reader import TransformersChatReader  # noqa: PLC0415

    embedder = TransformersEmbedder(
        args.encoder,
        revision=args.encoder_revision,
        pooling=args.pooling,
        query_prefix=args.query_prefix,
        document_prefix=args.document_prefix,
        max_length=args.max_length,
        device=args.device,
        local_files_only=True,
        local_artifact_sha256=args.encoder_local_artifact_sha256,
    )
    reader = TransformersChatReader(
        args.reader,
        revision=args.reader_revision,
        local_artifact_sha256=args.reader_local_artifact_sha256,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
    )
    report = run_equal_budget(
        args.dataset,
        protocol=protocol,
        protocol_sha256=protocol_sha256,
        split=args.split,
        embedder=embedder,
        reader_for_date=reader.protocol,
        reader_identity=reader.identity,
        case_limit=args.case_limit,
        include_answers=args.include_answers,
        progress=lambda message: print(message, flush=True),
    )
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, metrics in report["metrics"].items():
        print(
            f"{name}: accuracy={metrics['answer_accuracy']} "
            f"with_answer_turn={metrics['correct_with_answer_turn_rate']} "
            f"refusal_p/r={metrics['refusal_precision']}/{metrics['refusal_recall']} "
            f"tokens_mean={metrics['prompt_tokens_mean']}"
        )
    print(f"reader_fingerprint={report['reader_fingerprint']}")
    print(f"encoder_identity={report['embedding']['identity']}")
    print("Proxy-judged; no superiority claim.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["CONDITIONS", "EqualBudgetProtocol", "reader_fingerprint", "run_equal_budget"]
