"""Tests for the equal reader-budget answer runner and its scoring helpers."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.answer_scoring import (
    is_refusal,
    mcnemar_exact_p,
    normalize_answer,
    paired_bootstrap_ci,
    proxy_correct,
    token_f1,
)
from benchmarks.run_equal_budget import (
    EqualBudgetProtocol,
    reader_fingerprint,
    run_equal_budget,
)
from benchmarks.shared_reader import ReaderProtocol
from tests.test_phase_c_benchmark import _SemanticFixtureEmbedder


def _case(question_id: str, answer: str, *, abstention: bool = False) -> dict[str, object]:
    return {
        "question_id": question_id,
        "question_type": "single-session-user",
        "question": "What is tomorrow's weather?" if abstention else "What is my launch code?",
        "answer": answer,
        "question_date": "2026/03/01 (Sun) 12:00",
        "haystack_session_ids": ["gold", "noise"],
        "haystack_dates": ["2026/01/01 (Thu) 10:00", "2026/02/01 (Sun) 10:00"],
        "haystack_sessions": [
            [{"role": "user", "content": "My launch code is ORBIT-7.", "has_answer": not abstention}],
            [{"role": "assistant", "content": "A banana is yellow."}],
        ],
        "answer_session_ids": [] if abstention else ["gold"],
    }


class _EchoReader:
    """Answers with the first evidence line, or refuses when there is none."""

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def for_date(self, question_date: str) -> ReaderProtocol:
        def render(question: str, evidence: tuple[str, ...]) -> str:
            return f"date={question_date}\nq={question}\n" + "\n".join(evidence)

        def generate(prompt: str) -> str:
            self.prompts.append(prompt)
            evidence = "\n".join(prompt.split("\n")[2:]).strip()
            if not evidence or "weather" in prompt:
                return "I don't know."
            return evidence

        return ReaderProtocol(render=render, count_tokens=lambda text: len(text.split()), generate=generate)


_IDENTITY: dict[str, object] = {
    "model": "echo",
    "revision": "r1",
    "decoding": {"strategy": "greedy", "max_new_tokens": 64},
}


def _protocol(**overrides: object) -> EqualBudgetProtocol:
    values: dict[str, object] = {
        "name": "test",
        "split_salt": "salt",
        "dev_permille": 999,
        "reader_prompt_token_budget": 40,
        "retrieval_budget_tokens": 256,
        "candidate_limit": 4,
        "semantic_scan_cap": 8,
        "hybrid_channel_limit": 4,
        "hybrid_candidate_limit": 4,
        "hybrid_max_exact_candidates": 32,
    }
    values.update(overrides)
    return EqualBudgetProtocol(**values)  # type: ignore[arg-type]


class EqualBudgetRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def _write(self, rows: list[dict[str, object]]) -> Path:
        path = self.root / "subset.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        return path

    def _run(
        self,
        path: Path,
        protocol: EqualBudgetProtocol,
        split: str = "dev",
        reader_identity: dict[str, object] | None = None,
        **kwargs,
    ):
        reader = _EchoReader()
        embedder = _SemanticFixtureEmbedder()
        report = run_equal_budget(
            path,
            protocol=protocol,
            protocol_sha256="0" * 64,
            split=split,
            embedder=embedder,
            reader_for_date=reader.for_date,
            reader_identity=reader_identity or _IDENTITY,
            **kwargs,
        )
        return report, reader, embedder

    def test_four_conditions_share_one_budget_and_score_controls(self) -> None:
        path = self._write([_case("q1", "ORBIT-7"), _case("q2_abs", "n/a", abstention=True)])
        protocol = _protocol()
        self.assertEqual({protocol.split_of("q1"), protocol.split_of("q2_abs")}, {"dev"})
        report, reader, _ = self._run(path, protocol)

        self.assertEqual(len(reader.prompts), 8)
        metrics = report["metrics"]
        for name in ("evicortex", "hybrid", "no_memory", "oracle"):
            self.assertLessEqual(metrics[name]["prompt_tokens_max"], 40)
        self.assertEqual(metrics["oracle"]["answer_accuracy"], 1.0)
        self.assertEqual(metrics["oracle"]["correct_with_gold_session_rate"], 1.0)
        self.assertEqual(metrics["oracle"]["correct_with_answer_turn_rate"], 1.0)
        self.assertEqual(metrics["evicortex"]["turn_annotated_answerable"], 1)
        self.assertEqual(metrics["no_memory"]["answer_accuracy"], 0.0)
        self.assertEqual(metrics["no_memory"]["refusal_recall"], 1.0)
        self.assertEqual(metrics["evicortex"]["answer_accuracy"], 1.0)
        self.assertEqual(metrics["evicortex"]["gold_session_in_context_rate"], 1.0)
        paired = report["paired_evicortex_vs_hybrid"][0]
        self.assertEqual(paired["pairs"], 1)
        self.assertNotIn("answer", report["queries"]["evicortex"][0])
        self.assertFalse(report["evaluation_policy"]["superiority_claim"])

    def test_reference_answer_never_reaches_retrieval_or_reader(self) -> None:
        sentinel = "ANSWER_FIELD_SENTINEL"
        path = self._write([_case("q1", sentinel)])
        report, reader, embedder = self._run(path, _protocol(), include_answers=True)
        seen = embedder.seen_documents + embedder.seen_queries + reader.prompts
        self.assertTrue(seen)
        self.assertFalse(any(sentinel in text or "has_answer" in text for text in seen))
        self.assertIn("answer", report["queries"]["hybrid"][0])

    def test_tight_budget_packs_no_evidence_for_every_condition(self) -> None:
        path = self._write([_case("q1", "ORBIT-7")])
        report, reader, _ = self._run(path, _protocol(reader_prompt_token_budget=8))
        self.assertTrue(all(prompt.endswith("?\n") for prompt in reader.prompts))
        self.assertEqual(report["metrics"]["oracle"]["gold_session_in_context_rate"], 0.0)

    def test_heldout_requires_frozen_matching_protocol(self) -> None:
        path = self._write([_case("q1", "ORBIT-7")])
        with self.assertRaisesRegex(ValueError, "frozen"):
            self._run(path, _protocol(dev_permille=1), split="heldout")
        dataset_sha = self._run(path, _protocol())[0]["dataset"]["logical_json_sha256"]
        pins = {
            "dataset_logical_sha256": dataset_sha,
            "reader_fingerprint": reader_fingerprint(_IDENTITY),
            "encoder_identity": "tests.semantic-fixture.v1",
        }
        frozen = _protocol(dev_permille=1, frozen=True, pins=pins)
        report, _, _ = self._run(path, frozen, split="heldout")
        self.assertEqual(report["reader_fingerprint"], pins["reader_fingerprint"])
        with self.assertRaisesRegex(ValueError, "dataset_logical_sha256"):
            self._run(path, _protocol(dev_permille=1, frozen=True, pins={**pins, "dataset_logical_sha256": "f" * 64}), split="heldout")

    def test_heldout_rejects_same_model_with_changed_generation_cap(self) -> None:
        path = self._write([_case("q1", "ORBIT-7")])
        dataset_sha = self._run(path, _protocol())[0]["dataset"]["logical_json_sha256"]
        frozen = _protocol(
            dev_permille=1,
            frozen=True,
            pins={
                "dataset_logical_sha256": dataset_sha,
                "reader_fingerprint": reader_fingerprint(_IDENTITY),
                "encoder_identity": "tests.semantic-fixture.v1",
            },
        )
        changed = {**_IDENTITY, "decoding": {"strategy": "greedy", "max_new_tokens": 32}}
        with self.assertRaisesRegex(ValueError, "reader_fingerprint"):
            self._run(path, frozen, split="heldout", reader_identity=changed)
        reweighted = {**_IDENTITY, "local_artifact_sha256": "a" * 64}
        with self.assertRaisesRegex(ValueError, "reader_fingerprint"):
            self._run(path, frozen, split="heldout", reader_identity=reweighted)

    def test_answer_turn_check_is_stricter_than_session_check(self) -> None:
        row = _case("q1", "ORBIT-7")
        # Same gold session, but the annotated turn is a different (second) turn.
        row["haystack_sessions"][0] = [
            {"role": "user", "content": "My launch code is ORBIT-7."},
            {"role": "user", "content": "Weather note: rainy.", "has_answer": True},
        ]
        report, _, _ = self._run(self._write([row]), _protocol())
        evicortex = report["queries"]["evicortex"][0]
        self.assertTrue(evicortex["correct_with_gold_session"])
        self.assertFalse(evicortex["correct_with_answer_turn"])

    def test_oracle_respects_question_date_cutoff(self) -> None:
        row = _case("q1", "ORBIT-7")
        row["haystack_session_ids"] = ["gold", "noise", "future"]
        row["haystack_dates"] = [
            "2026/01/01 (Thu) 10:00",
            "2026/02/01 (Sun) 10:00",
            "2026/04/01 (Wed) 10:00",
        ]
        row["haystack_sessions"].append(
            [{"role": "user", "content": "My new launch code is NOVA-9.", "has_answer": True}]
        )
        row["answer_session_ids"] = ["gold", "future"]
        report, reader, _ = self._run(self._write([row]), _protocol())
        oracle_prompt = reader.prompts[3]
        self.assertIn("ORBIT-7", oracle_prompt)
        self.assertNotIn("NOVA-9", oracle_prompt)
        self.assertNotIn("future", report["queries"]["oracle"][0]["packed_session_ids"])

    def test_oracle_fallback_skips_future_answer_session(self) -> None:
        # The only annotated turn and the only answer session are after the cutoff,
        # so neither the annotated-turn path nor the session fallback may use them.
        row = _case("q1", "ORBIT-7")
        row["haystack_dates"][0] = "2026/05/01 (Fri) 10:00"
        report, reader, _ = self._run(self._write([row]), _protocol())
        self.assertTrue(reader.prompts[3].endswith("?\n"))
        self.assertEqual(report["queries"]["oracle"][0]["packed_session_ids"], [])

    def test_protocol_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "must pin"):
            _protocol(frozen=True)
        with self.assertRaisesRegex(ValueError, "retrieval_budget_tokens"):
            _protocol(retrieval_budget_tokens=10)
        protocol = _protocol(dev_permille=500)
        splits = {protocol.split_of(f"q{i}") for i in range(50)}
        self.assertEqual(splits, {"dev", "heldout"})
        self.assertEqual(protocol.split_of("q7"), _protocol(dev_permille=500).split_of("q7"))


class AnswerScoringTests(unittest.TestCase):
    def test_normalization_and_proxy_judge(self) -> None:
        self.assertEqual(normalize_answer("The Blue Cottage, on Willow-Lane!"), "blue cottage on willow lane")
        self.assertTrue(proxy_correct(question="", gold="Miso", answer="Your cat Miso."))
        self.assertFalse(proxy_correct(question="", gold="Miso", answer="I don't know."))
        self.assertFalse(proxy_correct(question="", gold="Miso", answer="Poppy"))
        self.assertAlmostEqual(token_f1("blue cottage", "the blue cottage on willow lane"), 4 / 7)

    def test_refusal_detection(self) -> None:
        for text in ("I don't know.", "I do not know", "That is not mentioned in the evidence."):
            self.assertTrue(is_refusal(text), text)
        self.assertFalse(is_refusal("Miso"))

    def test_paired_statistics(self) -> None:
        self.assertEqual(mcnemar_exact_p(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact_p(0, 6), 2 / 64)
        self.assertEqual(paired_bootstrap_ci([True] * 4, [True] * 4), (0.0, 0.0))
        low, high = paired_bootstrap_ci([True, True, False, True], [False, False, False, True])
        self.assertLessEqual(low, 0.5)
        self.assertGreaterEqual(high, 0.5)


class ReaderPromptTests(unittest.TestCase):
    def test_prompt_is_condition_independent_and_offline(self) -> None:
        from benchmarks.transformers_reader import (
            REFUSAL_TEXT,
            SYSTEM_PROMPT,
            TransformersChatReader,
            prompt_template_sha256,
            render_user_message,
        )

        empty = render_user_message("Q?", "2026/03/01 (Sun) 12:00", ())
        self.assertIn("(none)", empty)
        filled = render_user_message("Q?", "2026/03/01 (Sun) 12:00", ("a", "b"))
        self.assertIn("[1] a\n[2] b", filled)
        self.assertIn(REFUSAL_TEXT, SYSTEM_PROMPT)
        self.assertEqual(len(prompt_template_sha256()), 64)
        with self.assertRaisesRegex(ValueError, "pinned"):
            TransformersChatReader("org/model", revision="main")


if __name__ == "__main__":
    unittest.main()
