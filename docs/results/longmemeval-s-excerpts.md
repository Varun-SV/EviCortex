---
layout: docs
title: "LongMemEval-S excerpt visibility diagnostic"
---

# LongMemEval-S excerpt visibility diagnostic

This offline A/B used all 500 cases from the pinned official S release. It
isolates the recall excerpt change, comparing the pre-change engine
(`0045fcf`) with the merged engine (`318e67e`). Both used the same importer,
case order, chronological boundaries, lexical retrieval and caps. We did not
use a reader or compare against RAG.

| Estimated budget | Baseline | Focused excerpts | Gained / lost |
| ---: | ---: | ---: | ---: |
| 128 | 11 / 185 | 46 / 185 | 36 / 1 |
| 256 | 57 / 185 | 70 / 185 | 13 / 0 |
| 512 | 79 / 185 | 92 / 185 | 13 / 0 |

Of 470 answerable cases, only 185 had the normalized literal reference answer
inside an explicitly annotated raw turn. The table measures whether that string
survives inside an annotated packed excerpt, not whether the answer is
fully supported or a model would get it right. Ineligible questions
(paraphrase, derivation, and other cases without the literal string) are not
scored by this metric. All 500 cases met each budget on both sides.
Gold-session visibility did not change at any tested budget. The retrieval-only
no-evidence rate on 30 abstention cases stayed at 1/30; this is not a calibrated
refusal metric.

See [machine-readable aggregates](longmemeval-s-excerpts.json).
No benchmark conversations or answers are included.

## Reproduce

Use Python 3.12 with SQLite/FTS5, this checkout, and a separate base checkout.
Run these from the repository root. Pass an absolute path to the official S
artifact; the script verifies its checksum before using it.

```sh
git worktree add --detach /tmp/evicortex-excerpt-base 0045fcf37b8508ae23d5f9d92d105af40f07eac6
PYTHONPATH=/tmp/evicortex-excerpt-base/src python benchmarks/longmemeval_excerpt_probe.py /path/to/longmemeval_s_cleaned.json > /tmp/evicortex-excerpt-base.json
PYTHONPATH=src python benchmarks/longmemeval_excerpt_probe.py /path/to/longmemeval_s_cleaned.json > /tmp/evicortex-excerpt-current.json
```

The project hypothesis needs a separate held-out comparison: freeze the same
reader, tokenizer, prompt and time cutoff for EviCortex and a strong hybrid
chunk baseline; compare supported-answer accuracy at equal reader-token
budgets, plus temporal, update and abstention slices. Use only a separate
development split to tune retrieval/refusal, and disclose latency, token
use, and case-level gains and regressions. This lexical diagnostic does not
establish that result.
