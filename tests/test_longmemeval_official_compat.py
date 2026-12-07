"""Regression tests for compatibility with the pinned LongMemEval-S release."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks import longmemeval as adapter
from benchmarks.run_phase_c import _case_units


def _row(question_id="synthetic"):
    return {
        "question_id": question_id,
        "question_type": "single-session-user",
        "question": "How many marbles were there?",
        "answer": "17",
        "question_date": "2026/03/01 (Sun) 12:00",
        "haystack_session_ids": ["source", "other"],
        "haystack_dates": ["2026/02/01 (Sun) 10:00", "2026/01/01 (Thu) 10:00"],
        "haystack_sessions": [
            [{"role": "user", "content": "There were 17 marbles.", "has_answer": True}],
            [{"role": "assistant", "content": "We practiced drawing."}],
        ],
        "answer_session_ids": ["source"],
    }


class OfficialLongMemEvalCompatibilityTests(unittest.TestCase):
    def _load(self, row, *, pinned=True):
        content = json.dumps([row]).encode("utf-8")
        simulated_pins = (
            {hashlib.sha256(content).hexdigest(): adapter.LONGMEMEVAL_VARIANT}
            if pinned else {}
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / adapter.LONGMEMEVAL_VARIANT
            path.write_bytes(content)
            with patch.dict(adapter._OFFICIAL_VARIANT_BY_SHA256, simulated_pins):
                return adapter.load_longmemeval(path).cases[0]

    def test_duplicate_source_retains_physical_occurrences_and_unique_units(self):
        row = _row()
        row["haystack_session_ids"][1] = "source"
        case = self._load(row)
        self.assertEqual([s.session_id for s in case.sessions], ["source", "source"])
        self.assertEqual([s.occurrence_index for s in case.sessions], [0, 1])
        self.assertEqual([s.date for s in case.sessions], row["haystack_dates"])
        self.assertEqual([s.turns[0].content for s in case.sessions],
                         ["There were 17 marbles.", "We practiced drawing."])
        self.assertEqual([s.turns[0].has_answer for s in case.sessions], [True, False])
        units = _case_units(case)
        self.assertEqual(len({unit.unit_id for unit in units}), 2)
        self.assertEqual(case.answer_session_ids, ("source",))
        with self.assertRaises(ValueError):
            self._load(row, pinned=False)

    def test_unique_source_ids_keep_existing_phase_c_unit_ids(self):
        case = self._load(_row())
        self.assertEqual(
            [unit.unit_id for unit in _case_units(case)],
            ["source::turn:000000", "other::turn:000000"],
        )

    def test_pinned_abstention_preserves_annotations_but_skips_metrics(self):
        row = _row("synthetic_abs")
        case = self._load(row)
        self.assertTrue(case.is_abstention)
        self.assertEqual(case.answer_session_ids, ("source",))
        self.assertTrue(case.sessions[0].turns[0].has_answer)
        self.assertFalse(case.sessions[1].turns[0].has_answer)
        self.assertEqual(adapter.session_retrieval_metrics(case, ("source",)),
                         {"skipped_abstention": True})
        with self.assertRaises(ValueError):
            self._load(row, pinned=False)

    def test_pinned_integer_answer_is_preserved_not_stringified(self):
        row = _row()
        row["answer"] = 17
        answer = self._load(row).answer
        self.assertIs(type(answer), int)
        self.assertEqual(answer, 17)
        with self.assertRaises(ValueError):
            self._load(row, pinned=False)

    def test_pinned_session_gold_does_not_fabricate_turn_labels(self):
        row = _row()
        row["answer_session_ids"].append("other")
        row["haystack_sessions"][1][0]["content"] = "There were 17 marbles."
        case = self._load(row)
        self.assertEqual(case.answer_session_ids, ("source", "other"))
        self.assertEqual([s.turns[0].has_answer for s in case.sessions], [True, False])
        report = adapter.session_retrieval_metrics(case, ("other",), cutoffs=(1,))
        self.assertEqual(report["recall_fraction@1"], 0.5)
        with self.assertRaises(ValueError):
            self._load(row, pinned=False)

    def test_pinning_does_not_disable_structural_validation(self):
        for kind in ("misaligned arrays", "unknown gold", "invalid turn flag", "boolean answer"):
            with self.subTest(kind=kind):
                row = _row()
                if kind == "misaligned arrays":
                    row["haystack_dates"].pop()
                elif kind == "unknown gold":
                    row["answer_session_ids"].append("missing")
                elif kind == "invalid turn flag":
                    row["haystack_sessions"][0][0]["has_answer"] = "true"
                else:
                    row["answer"] = True
                with self.assertRaises(ValueError):
                    self._load(row)
