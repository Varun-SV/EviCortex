---
layout: docs
title: "Equal-budget answer protocol (issue #8)"
---

# Equal-budget answer protocol (issue #8)

Status: the runner, shared reader, pinned offline chat reader, controls, scorer and
paired statistics are implemented and covered by deterministic tests. No model run has
been recorded yet, so there is no answer-quality result and no superiority claim.

## Question

At the same exact reader-token input budget, with the same reader, does EviCortex
evidence lead to more correct answers, grounded in the right evidence, than a metadata-aware hybrid
chunk baseline?

## What each case runs

`python -m benchmarks.run_equal_budget` processes one protocol split of LongMemEval:

1. The same label-free turn evidence (`EVIDENCE_UNIT_POLICY` from Phase C) goes into
   EviCortex and the diagnostic hybrid comparator, each in a fresh store.
2. Both systems get the same query, `as_of` boundary (the question date), candidate
   limit and retrieval budget. The retrieval budget is at least the reader budget, so the
   shared packer, not either system's own compiler, makes the final cut.
3. Two controls are added: **no memory** (no evidence) and **oracle** (the annotated
   answer turns, or every turn of the answer sessions when none is annotated). Labels are
   used only to select the oracle control's evidence, and only turns dated at or before the
   question date are eligible, the same boundary both retrievers apply.
4. `read_conditions` packs each ranked list as whole passages under one exact cap,
   counted with the reader's own tokenizer over the fully rendered chat prompt, then
   generates greedily with one reader. Every passage gets the same date prefix.
5. A separate judge scores answers after generation.

## Metrics

- **Answer accuracy** on answerable questions.
- **Correct with gold session** (session-level proxy): judged correct and any turn from a
  gold session is in the packed context. A lucky guess next to an unrelated excerpt from the
  right session still counts, so this is not support.
- **Correct with answer turn** (turn-level proxy): judged correct and a packed passage comes
  from a turn annotated `has_answer`. A hybrid chunk counts when it is part of that turn.
  It is reported only for answerable cases with turn annotations, and labels are read only
  after generation. This is still not a span-level or citation judgment of support; that
  needs a citation judge before any "supported answer" claim.
- **Refusal precision and recall** on `_abs` questions, and the false-refusal rate on
  answerable ones. Abstention questions count as correct only when the reader refuses.
- Breakdown by question type, including `temporal-reasoning` and `knowledge-update`.
- Prompt tokens, passages in context, retrieval, ingestion and generation latency.
- EviCortex vs. hybrid paired comparison: accuracy difference, paired bootstrap 95% CI,
  and an exact McNemar test over discordant questions.

Reports contain question IDs and scores, not dataset text or generated answers. Pass
`--include-answers` only for local debugging and don't publish that output.

## Judge

The default judge is a lexical proxy (normalized containment, or token F1 >= 0.5). It is
not the official LongMemEval GPT-4o judge, and it under-credits paraphrased answers and
temporal arithmetic. Any `AnswerJudge` callable can replace it; the report records the
judge label.

## Freezing and splits

The protocol file ([`benchmarks/protocols/equal-budget-v1.json`](../benchmarks/protocols/equal-budget-v1.json))
fixes the split salt, dev fraction (20%), budgets, candidate limits and hybrid
configuration. Its SHA-256 is written into every report. Each question ID is assigned to
`dev` or `heldout` by a salted hash, so the split does not depend on dataset order.

- Use `--split dev` freely to debug, pick the reader and budget, and calibrate refusal.
- Before the first held-out run, fill in `pins` (dataset logical SHA-256, reader
  fingerprint, encoder identity), set `"frozen": true`, and commit the file. A dev run
  prints the reader fingerprint and encoder identity to copy. The runner refuses
  `--split heldout` unless the protocol is frozen and every pin matches the supplied
  dataset, reader and encoder.
- The reader fingerprint is the SHA-256 of the reader's full canonical identity: model,
  requested and resolved revision, local artifact digest, chat and prompt template hashes,
  decoding settings (including `--max-new-tokens`), dtype, device and context window.
  Changing any of them, or pointing the same path at new weights with a new digest, is a
  different reader.
- Don't change a frozen protocol. Start `equal-budget-v2` instead and report both.

## Reproduction

Requires the `local-transformers` extra and locally cached models; the runner forces
`local_files_only`.

```powershell
$env:PYTHONPATH = "src"
python -m benchmarks.run_equal_budget `
  --protocol benchmarks/protocols/equal-budget-v1.json --split dev `
  --dataset C:/data/longmemeval_s_cleaned.json `
  --encoder unsloth/bge-small-en-v1.5 `
  --encoder-revision 7382f1122c10708a1faa0bbe548674a14b1ffe7e `
  --pooling cls `
  --query-prefix="Represent this sentence for searching relevant passages: " `
  --document-prefix= `
  --reader <org/instruct-model> --reader-revision <40-char commit> `
  --case-limit 10 --output equal-budget-dev.json
```

## Known limits

- Ingestion is still per turn. The issue's compute checkpoint applies: profile on a fixed
  sample before starting the full held-out split on CPU.
- One reader, one budget and greedy decoding per protocol. Budget sweeps need separate
  frozen protocols.
- The hybrid comparator is the repository's diagnostic baseline, not an external system.
