"""Transaction-time (``known_at``) contracts for recall and expansion.

A view at ``known_at`` must equal what the same calls returned before anything later was
recorded. Every check therefore captures a real result, appends to the same ledger, and
asks again.
"""

from __future__ import annotations

from dataclasses import replace
import io
import itertools
import json
from pathlib import Path
import random
import tempfile
from typing import Any
import unittest

from evicortex import ClaimInput, EviCortex, HashingEmbedder, MemoryRecord
from evicortex.cli import main as cli_main
from evicortex.retrieval import DeterministicRetriever, MemoryCapsule
from evicortex.tools import MemoryToolkit

NAMESPACE = "lab/alpha"
QUERY = "What is the Lumen launch city?"
FEBRUARY = "2025-02-01T00:00:00Z"
AFTER_CORRECTION = "2025-04-02T00:00:00Z"


def _announce(
    memory: EviCortex,
    city: str,
    recorded_at: str,
    source: str,
    *,
    supersedes: str | None = None,
    effective: str | None = None,
    namespace: str = NAMESPACE,
) -> MemoryRecord:
    since = f", effective {effective}" if effective else ""
    return memory.remember(
        namespace=namespace,
        source=source,
        content=f"The Lumen launch city is {city}{since}.",
        occurred_at=recorded_at,
        recorded_at=recorded_at,
        claims=[
            ClaimInput(
                "Lumen", "launch_city", city, valid_from=effective, supersedes=supersedes
            )
        ],
    )


def _without_echo(capsule: MemoryCapsule) -> MemoryCapsule:
    """Drop the echoed cutoff and trace wording so only the view itself is compared."""

    def plain(reasons: Any) -> Any:
        return tuple(
            replace(
                reason,
                detail=";".join(
                    part
                    for part in reason.detail.split(";")
                    if not part.startswith("known-at=")
                ),
            )
            for reason in reasons
        )

    return replace(
        capsule,
        known_at=None,
        facts=tuple(replace(item, reasons=plain(item.reasons)) for item in capsule.facts),
        episodes=tuple(
            replace(item, reasons=plain(item.reasons)) for item in capsule.episodes
        ),
        trace=tuple(replace(item, reasons=plain(item.reasons)) for item in capsule.trace),
    )


class KnownAtTests(unittest.TestCase):
    def setUp(self) -> None:
        self.memory = EviCortex.open(":memory:", embedder=HashingEmbedder(dimensions=64))
        self.addCleanup(self.memory.close)

    def _recall(self, known_at: str | None = None, **options: Any) -> MemoryCapsule:
        return self.memory.recall(
            **{
                "namespace": NAMESPACE,
                "query": QUERY,
                "as_of": FEBRUARY,
                "known_at": known_at,
                **options,
            }
        )

    def test_february_is_unchanged_when_april_is_recorded(self) -> None:
        for effective, february_as_known_in_april in (
            (None, ("Dublin", "brief/v1", "2025-04-01T00:00:00.000000Z")),
            ("2025-01-15", ("Oslo", "brief/v2", None)),
        ):
            with self.subTest(effective=effective), EviCortex.open(
                ":memory:", embedder=HashingEmbedder(dimensions=64)
            ) as self.memory:
                original = _announce(self.memory, "Dublin", "2025-01-01", "brief/v1")
                capsule = self._recall()
                record = self.memory.expand(namespace=NAMESPACE, memory_id=original.id)
                self.assertEqual([fact.value for fact in capsule.facts], ["Dublin"])

                correction = _announce(
                    self.memory,
                    "Oslo",
                    "2025-04-01",
                    "brief/v2",
                    supersedes=original.claims[0].id,
                    effective=effective,
                )
                # Without known_at, the later record does change the February capsule.
                self.assertNotEqual(self._recall(), capsule)

                view = self._recall(FEBRUARY)
                self.assertEqual(_without_echo(view), capsule)
                self.assertNotIn("2025-04-01", view.to_prompt())
                self.assertEqual(
                    self.memory.expand(
                        namespace=NAMESPACE, memory_id=original.id, known_at=FEBRUARY
                    ),
                    record,
                )
                with self.assertRaises(KeyError):
                    self.memory.expand(
                        namespace=NAMESPACE, memory_id=correction.id, known_at=FEBRUARY
                    )

                # Advancing only known_at must reveal the correction, and no more.
                (fact,) = self._recall(AFTER_CORRECTION).facts
                cited = self.memory.expand(
                    namespace=NAMESPACE,
                    memory_id=fact.evidence_ids[0],
                    known_at=AFTER_CORRECTION,
                )
                self.assertEqual(
                    (fact.value, cited.source, fact.valid_to), february_as_known_in_april
                )

    def test_cutoff_includes_records_from_that_exact_instant(self) -> None:
        record = _announce(self.memory, "Dublin", "2025-01-01T00:00:00Z", "brief/v1")
        as_of = "2025-06-01T00:00:00Z"
        self.assertEqual(self._recall("2024-12-31T23:59:59.999999Z", as_of=as_of).facts, ())
        self.assertEqual(
            self._recall("2025-01-01T01:00:00+01:00", as_of=as_of).evidence_ids,
            (record.id,),
        )

    def test_late_evidence_without_claims_stays_hidden(self) -> None:
        note = self.memory.remember(
            namespace=NAMESPACE,
            content="Oslo is the Lumen launch city.",
            occurred_at="2025-01-15",
            recorded_at="2025-04-01",
        )
        self.assertIn(note.id, self._recall().evidence_ids)
        self.assertEqual(self._recall(FEBRUARY).evidence_ids, ())

    def test_an_expanded_claim_does_not_name_an_unknown_predecessor(self) -> None:
        # Replayed ledgers can record a successor before the claim it replaces.
        original = _announce(
            self.memory, "Dublin", "2025-04-01", "late import", effective="2025-01-01"
        )
        successor = _announce(
            self.memory, "Oslo", "2025-01-15", "brief/v2", supersedes=original.claims[0].id
        )
        (claim,) = self.memory.expand(
            namespace=NAMESPACE, memory_id=successor.id, known_at=FEBRUARY
        ).claims
        self.assertIsNone(claim.supersedes)

    def test_namespaces_stay_isolated_and_missing_ids_look_the_same(self) -> None:
        other = _announce(self.memory, "Tokyo", "2024-11-01", "other", namespace="lab/beta")
        late = _announce(self.memory, "Oslo", "2025-04-01", "brief/v2")
        self.assertEqual(self._recall(FEBRUARY).evidence_ids, ())
        for memory_id in (other.id, late.id, "mem_missing"):
            with self.assertRaises(KeyError) as caught:
                self.memory.expand(
                    namespace=NAMESPACE, memory_id=memory_id, known_at=FEBRUARY
                )
            self.assertEqual(caught.exception.args, (f"memory evidence not found: {memory_id}",))

    def test_purged_evidence_never_returns_in_an_earlier_view(self) -> None:
        original = _announce(self.memory, "Dublin", "2025-01-01", "brief/v1")
        correction = _announce(
            self.memory,
            "Oslo",
            "2025-04-01",
            "brief/v2",
            supersedes=original.claims[0].id,
            effective="2025-01-15",
        )
        self.memory.purge_memory(namespace=NAMESPACE, memory_id=correction.id)
        for known_at in (FEBRUARY, AFTER_CORRECTION):
            # The purge keeps only an undated boundary, so the view abstains after it
            # instead of guessing whether that boundary was known yet.
            self.assertEqual(self._recall(known_at).evidence_ids, ())
            (fact,) = self._recall(known_at, as_of="2025-01-10").facts
            self.assertEqual(fact.value, "Dublin")

        self.memory.purge_memory(namespace=NAMESPACE, memory_id=original.id)
        self.assertEqual(self._recall(FEBRUARY, as_of="2025-01-10").evidence_ids, ())
        self.assertTrue(self.memory.verify_integrity().ok)

    def test_every_past_view_of_a_random_ledger_can_be_replayed(self) -> None:
        """Capture each state as it is written, then ask the finished ledger for it."""

        generator = random.Random(20250401)
        cities = ("Dublin", "Oslo", "Tokyo", "Lima")
        points = [f"2025-{month:02d}-15T00:00:00Z" for month in range(1, 13)]
        requests = [
            {"query": query, "as_of": as_of, "limit": limit, "budget_tokens": 2048}
            for query, as_of, limit in itertools.product(
                (QUERY, "team:0 owner", "Lumen without Oslo"), (*points[::4], None), (2, 20)
            )
        ]
        open_claims: list[tuple[str, str, str]] = []
        captured = []
        for step in range(24):
            recorded_at = f"2025-01-01T00:{step:02d}:00Z"
            subject, predicate = generator.choice(
                (("Lumen", "launch_city"), ("team:0", "owner"))
            )
            valid_from = generator.choice(points)
            replaceable = [
                item
                for item in open_claims
                if item[1] == subject and item[2] < valid_from
            ]
            replaced = generator.choice(replaceable) if replaceable else None
            later = [point for point in points if point > valid_from]
            declared_end = (
                generator.choice(later) if later and generator.random() < 0.3 else None
            )
            city = generator.choice(cities)
            record = self.memory.remember(
                namespace=NAMESPACE,
                content=f"{subject} {predicate} is {city}, note {step}.",
                occurred_at=generator.choice(points),
                recorded_at=recorded_at,
                claims=()
                if generator.random() < 0.2
                else (
                    ClaimInput(
                        subject,
                        predicate,
                        city,
                        valid_from=valid_from,
                        valid_to=declared_end,
                        supersedes=replaced[0] if replaced else None,
                    ),
                ),
            )
            if record.claims:
                if replaced:
                    open_claims.remove(replaced)
                open_claims.append((record.claims[0].id, subject, valid_from))
            captured.append(
                (
                    recorded_at,
                    [self.memory.recall(namespace=NAMESPACE, **item) for item in requests],
                    record.id,
                )
            )
        ids = [memory_id for _, _, memory_id in captured]
        for position, (known_at, capsules, _) in enumerate(captured):
            for request, expected in zip(requests, capsules, strict=True):
                with self.subTest(known_at=known_at, **request):
                    view = self.memory.recall(
                        namespace=NAMESPACE, known_at=known_at, **request
                    )
                    self.assertEqual(_without_echo(view), expected)
            for memory_id in ids[position + 1 :]:
                with self.assertRaises(KeyError):
                    self.memory.expand(
                        namespace=NAMESPACE, memory_id=memory_id, known_at=known_at
                    )

    def test_a_store_that_cannot_filter_by_known_at_is_refused(self) -> None:
        class LegacyStore:
            def search_claims(self, namespace: str, query: str, as_of: Any = None) -> tuple:
                return ()

            search_memories = search_claims

        retriever = DeterministicRetriever(LegacyStore())
        request = {"namespace": NAMESPACE, "query": QUERY, "budget_tokens": 256}
        retriever.recall(**request)
        with self.assertRaisesRegex(TypeError, "known_at"):
            retriever.recall(**request, known_at=FEBRUARY)

    def test_the_capsule_states_its_cutoff_only_when_one_is_set(self) -> None:
        self.assertNotIn("known_at", json.loads(self._recall().to_prompt()))
        self.assertEqual(
            json.loads(self._recall("2025-02-01").to_prompt())["known_at"], FEBRUARY
        )
        with self.assertRaises(ValueError):
            self._recall("not a date")


class KnownAtInterfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = str(Path(directory.name) / "memory.db")
        with EviCortex.open(self.database) as memory:
            original = _announce(memory, "Dublin", "2025-01-01", "brief/v1")
            self.original = original.id
            self.correction = _announce(
                memory,
                "Oslo",
                "2025-04-01",
                "brief/v2",
                supersedes=original.claims[0].id,
                effective="2025-01-15",
            ).id

    def test_tools_accept_known_at_for_recall_and_expand(self) -> None:
        with MemoryToolkit.open(self.database, namespace=NAMESPACE) as toolkit:
            recall = toolkit.call(
                "memory_recall", {"query": QUERY, "as_of": FEBRUARY, "known_at": FEBRUARY}
            )
            self.assertEqual(recall["evidence_ids"], [self.original])
            arguments = {"memory_id": self.original, "known_at": FEBRUARY}
            (claim,) = toolkit.call("memory_expand", arguments)["memory"]["claims"]
            self.assertEqual((claim["status"], claim["valid_to"]), ("active", None))
            hidden = toolkit.call("memory_expand", {**arguments, "memory_id": self.correction})
            self.assertEqual(hidden["error"]["code"], "not_found")
            invalid = toolkit.call("memory_expand", {**arguments, "known_at": "someday"})
            self.assertEqual(invalid["ok"], False)

    def test_cli_accepts_known_at_for_recall_and_expand(self) -> None:
        def run(*arguments: str) -> tuple[int, str]:
            output = io.StringIO()
            scope = ("--database", self.database, "--namespace", NAMESPACE, "--json")
            code = cli_main(
                [arguments[0], *scope, *arguments[1:], "--known-at", FEBRUARY],
                stdout=output,
                stderr=io.StringIO(),
            )
            return code, output.getvalue()

        code, text = run("recall", "--query", QUERY, "--as-of", FEBRUARY)
        self.assertEqual((code, json.loads(text)["capsule"]["evidence_ids"]), (0, [self.original]))
        code, text = run("expand", "--memory-id", self.original)
        self.assertEqual((code, json.loads(text)["memory"]["claims"][0]["status"]), (0, "active"))
        code, text = run("expand", "--memory-id", self.correction)
        self.assertNotEqual(code, 0)
        self.assertNotIn("Oslo", text)


if __name__ == "__main__":
    unittest.main()
