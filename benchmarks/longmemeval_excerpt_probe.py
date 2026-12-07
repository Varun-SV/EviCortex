"""Offline lexical A/B over the checksum-pinned LongMemEval-S release."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path.cwd()))
from benchmarks.longmemeval import load_longmemeval, official_longmemeval_variant
from benchmarks.run_phase_c import _benchmark_timestamp, _case_units
from evicortex import EviCortex

def norm(text):
    return " " + " ".join(re.findall(r"[^\W_]+", str(text).casefold())) + " "

dataset = load_longmemeval(sys.argv[1])
assert official_longmemeval_variant(dataset.sha256) == "longmemeval_s_cleaned.json"
assert len(dataset.cases) == 500
budgets = (128, 256, 512)
totals = {n: Counter() for n in budgets}
by_type = {}
rows = []
for i, case in enumerate(dataset.cases, 1):
    gold = {(s.occurrence_index, j) for s in case.sessions for j, t in enumerate(s.turns) if t.has_answer}
    answer = norm(case.answer)
    eligible = not case.is_abstention and len(answer) > 2 and any(
        answer in norm(case.sessions[occ].turns[j].content) for occ, j in gold
    )
    timestr = _benchmark_timestamp(case.question_date, field="question_date")
    types = by_type.setdefault(case.question_type, {n: Counter() for n in budgets})
    row = {"case_index": i, "type": case.question_type, "metrics": {}}
    with EviCortex.open() as memory:
        indexed = {}
        for unit in _case_units(case):
            evidence = memory.remember(
                namespace=case.namespace, content=unit.content, source=unit.unit_id,
                occurred_at=unit.occurred_at, recorded_at=unit.occurred_at, idempotency_key=unit.unit_id)
            indexed[evidence.id] = (unit.session_id, unit.session_occurrence_index, unit.turn_index)
        for n in budgets:
            capsule = memory.recall(namespace=case.namespace, query=case.question, budget_tokens=n, as_of=timestr, limit=20)
            details = [(indexed[e.memory_id], e.excerpt) for e in capsule.episodes]
            assert capsule.estimated_tokens <= n
            c = Counter(budget_pass=1)
            if case.is_abstention:
                c.update(abstentions=1, abstention_no_evidence=int(not details))
            else:
                c.update(answerable=1,
                         any_gold_session=int(any(sid in case.answer_session_ids for (sid, _, _), _ in details)),
                         any_annotated_turn=int(any((occ, j) in gold for (_, occ, j), _ in details)),
                         literal_eligible=int(eligible),
                         gold_literal_visible=int(eligible and any((occ, j) in gold and answer in norm(ex) for (_, occ, j), ex in details)))
            totals[n].update(c)
            types[n].update(c)
            row["metrics"][n] = dict(c)
    rows.append(row)
    if i % 50 == 0:
        print(f"{i}/{len(dataset.cases)}", file=sys.stderr, flush=True)
print(json.dumps({"cases": len(dataset.cases), "sha256": dataset.sha256, "totals": totals,
                  "by_type": by_type, "rows": rows}, indent=2))
