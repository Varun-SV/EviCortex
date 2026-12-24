---
layout: docs
title: "Documentation"
---

# EviCortex documentation

EviCortex is a pre-alpha, local-first Python research kernel for evidence-preserving,
temporal memory in LLM applications. It stores exact source observations, derives
rebuildable views, and compiles traceable evidence into a hard estimated-token context budget.

The project is testing a research hypothesis; it has not established that it is better
than a tuned dense, hybrid, graph, agentic, or production RAG system. Start with the
[getting-started guide](getting-started.md) to run the implemented kernel.

## Choose a path

| Goal | Start here |
| --- | --- |
| Install EviCortex and run a temporal-memory example | [Getting started](getting-started.md) |
| Understand evidence, claims, time, projections, and capsules | [Core concepts](concepts.md) |
| Look up public classes, methods, and provider options | [API guide](api-guide.md) |
| Connect Claude, ChatGPT/Codex, Gemini, Grok, Kimi, DeepSeek or another LLM | [Use with any LLM](integrations.md) |
| Reproduce tests and research checkpoints | [Benchmarking and reproducibility](benchmarking.md) |
| Check current limitations, security boundaries, and common questions | [FAQ and limitations](faq.md) |

## Recommended learning path

1. Follow [Getting started](getting-started.md) and inspect the returned
   `MemoryCapsule`.
2. Read [Core concepts](concepts.md), especially namespaces, temporal revisions, and
   the difference between exact evidence and derived claims.
3. Use the [API guide](api-guide.md) when integrating the embedded library.
4. Read [FAQ and limitations](faq.md) before evaluating EviCortex for real data or a
   multi-user application.
5. Use [Benchmarking and reproducibility](benchmarking.md) before interpreting or
   publishing performance results.

## Design and research record

These documents describe the deeper design, evaluation contract, and retained results:

- [Architecture and invariants](architecture.md)
- [Benchmark contract](benchmark-contract.md)
- [ADR 0001: local Python and SQLite kernel](decisions/0001-local-first-python-sqlite.md)
- [Prototype A result](results/prototype-a.md)
- [Prototype B semantic and extraction plan](phase-b.md)
- [Prototype B diagnostic result](results/prototype-b-diagnostic.md)
- [Phase C pinned semantic evaluation](phase-c.md)
- [Phase C semantic smoke result](results/prototype-c-semantic-smoke.md)
- [Phase C machine-readable smoke artifact](results/prototype-c-semantic-smoke.json)
- [Phase D protocol: answer-level comparison against other memory systems](phase-d.md)
- [Phase D result: LoCoMo and LongMemEval with a shared reader and blinded judge](results/phase-d.md)
- [Phase D machine-readable summary](results/phase-d/summary.json)

The result files are engineering checkpoints with named configurations and explicit
claim boundaries. The synthetic suites are useful for regression testing, but they are
not substitutes for official external benchmarks, a shared reader model, calibrated
abstention, or statistically powered comparisons.

## Current implementation boundary

Implemented today:

- a Python 3.12 embedded library backed by SQLite and FTS5;
- immutable evidence records with provenance, occurrence time, and recording time;
- explicit versioned claims, current and historical valid-time recall, and conflict
  surfacing;
- lexical, entity, graph, temporal, and optional exact-semantic retrieval;
- deterministic context packing, stable evidence IDs, and retrieval traces;
- provider-neutral extraction, embedding, and reranking contracts;
- deterministic diagnostic providers and an optional pinned local Transformers adapter;
- integrity checks, deterministic index rebuilds, semantic repair, and scoped purge; and
- synthetic benchmark runners plus a strict LongMemEval-schema retrieval runner.

Not yet established or production-ready:

- authentication or authorization, encryption, a network service, or distributed storage;
- natural-language claim extraction supplied by EviCortex;
- approximate-nearest-neighbor retrieval at large scale;
- calibrated unsupported-query refusal or reader answer accuracy;
- transaction-time (`known_at`) views that survive a purge unchanged; or
- superiority over a strong RAG or memory system.

See [FAQ and limitations](faq.md) for the operational consequences of these boundaries.
