# EviCortex

[Website](https://varun-sv.github.io/EviCortex/) ·
[Documentation](docs/index.md) ·
[![CI](https://github.com/Varun-SV/EviCortex/actions/workflows/ci.yml/badge.svg)](https://github.com/Varun-SV/EviCortex/actions/workflows/ci.yml) ·
[![License: MIT](https://img.shields.io/badge/License-MIT-57d9a3.svg)](LICENSE) ·
[![DOI](https://zenodo.org/badge/1306940408.svg)](https://doi.org/10.5281/zenodo.24963227)

**Give an AI assistant memory it can cite, even when facts change.**

A chat history can contain “I prefer light mode” and, months later, “I switched to dark.”
EviCortex keeps both observations and, when the change is recorded as a claim that
supersedes the old one, returns the preference that was valid on the date you ask about. The LLM gets a compact context packet with evidence IDs it can use
to fetch the original text. The memory runs locally in Python and SQLite.

**Research question:** Can that design preserve more of the right evidence in a smaller
prompt than chunk retrieval, without hurting answer accuracy? **That is not proven yet.**

> **Project status:** pre-alpha research software. The kernel is executable and tested, but
> no result so far shows EviCortex answering better than RAG or Mem0.

## What we measured

In a before/after [LongMemEval-S diagnostic](docs/results/longmemeval-s-excerpts.md),
query-focused excerpts kept the literal answer inside more short context packets. The
same lexical retrieval (no semantic channel) ran on all **500 questions**. The table
scores only the **185** of 470 answerable cases whose literal reference answer appeared
in an annotated evidence turn; paraphrased or derived answers are not scored.

![Grouped bars of literal-answer visibility: 11 to 46 at 128 tokens, 57 to 70 at 256, and 79 to 92 at 512.](assets/longmemeval-excerpt-visibility.svg)

| Estimated token cap | Before | With query-focused excerpts | Gained / lost |
| ---: | ---: | ---: | ---: |
| **128** | 11 / 185 | **46 / 185** | 36 / 1 |
| 256 | 57 / 185 | **70 / 185** | 13 / 0 |
| 512 | 79 / 185 | **92 / 185** | 13 / 0 |

This measures whether the answer text survived packing, **not** whether an LLM answered
correctly. It compares two EviCortex versions, not EviCortex against RAG. All 500 cases
met every token cap. Gold-session visibility and abstention behavior did not change.

An [earlier answer-level study](docs/results/phase-d.md), run before the excerpt change,
found EviCortex comparable to Mem0 and RAG on LoCoMo at 4,000 tokens, behind Mem0 and
dense RAG at 1,000 tokens, and behind dense RAG on its LongMemEval-S sample. The [equal-budget reader benchmark](docs/equal-budget-protocol.md)
is the next test of the current system; no held-out answer result is claimed.

## Proposed architecture

EviCortex separates three concerns that conventional RAG pipelines often couple:

1. **Evidence ledger (“Genome”)** — append-only, digest-verified source material with
   provenance and both event time and ingestion time. This is the lossless source of truth.
2. **Memory indexes (“Engram”)** — rebuildable episodic, semantic, temporal, lexical,
   and graph views. Corrections create history-aware revisions instead of destroying the
   evidence that supported an older belief.
3. **Context compiler (“Transcript”)** — query-specific retrieval, conflict resolution,
   and evidence packing under a strict estimated-token budget. Returned items retain stable IDs so
   an agent can expand only the details it needs.

This is not yet proven to outperform a strong RAG system. The repository now contains a
deterministic kernel, durable extraction/embedding projections, two controlled comparators,
an offline pinned dense-encoder adapter, and a strict LongMemEval retrieval runner. The real
encoder has passed a tiny local semantic smoke. The full official LongMemEval-S release
now imports, and a [lexical excerpt diagnostic](docs/results/longmemeval-s-excerpts.md)
shows improved literal evidence visibility. The shared-reader runner is implemented;
held-out answer evaluation, calibrated abstention, and ANN scale gates remain open.

## Initial scope

- Local-first Python library with SQLite/FTS5 and no required cloud service.
- Immutable observations plus valid-time, versioned claims and separate recording timestamps.
- Namespace isolation for users, agents, and applications.
- Hybrid lexical, exact-semantic, entity, graph, and temporal retrieval with a complete
  score trace.
- Provider-neutral embedding and claim-extraction contracts with durable span provenance.
- Bounded, citation-bearing memory capsules for LLM prompts.
- Reproducible fixed-chunk and metadata-aware hybrid diagnostic comparisons.

Out of scope for the first prototype: training a new foundation model, storing memories
inside model weights, claiming biological fidelity, or promising perfect recall. Durable
storage can be lossless; retrieval is probabilistic and must be measured.

Prototype A is an embedded research library, not a tenant-security boundary. A namespace is
a required retrieval scope supplied by the caller; the host application must authenticate
the caller and authorize that scope. The local SQLite file is not encrypted, and hard purge
removes logical records but does not promise forensic erasure from backups or storage media.

## Quickstart

EviCortex requires Python 3.12 and has no runtime dependencies outside the standard library.
From a source checkout:

```powershell
python -m pip install -e .
evicortex demo --json --budget-tokens 320
python examples/quickstart.py
python examples/phase_b_diagnostic.py
```

The `evicortex demo` command runs offline against a temporary database and shows a
correction, current recall, historical recall, stable evidence IDs, and exact evidence
expansion. `evicortex --help` lists the `remember`, `recall`, `expand` and `check`
commands, all of which can emit JSON with `--json`, plus `mcp` and `tools` for
[connecting an LLM](docs/integrations.md).

The public API stores exact evidence plus optional structured claims, then returns a compact
prompt payload under a hard estimated-token budget:

```python
from evicortex import ClaimInput, EviCortex

with EviCortex.open("memory.db") as memory:
    record = memory.remember(
        namespace="assistant/user-1",
        content="Ada prefers the dark interface theme.",
        source="conversation/42",
        occurred_at="2026-04-18T09:30:00Z",
        claims=[ClaimInput("user:ada", "prefers_theme", "dark")],
    )
    capsule = memory.recall(
        namespace="assistant/user-1",
        query="Which interface theme does Ada prefer?",
        budget_tokens=300,
    )
    print(capsule.to_prompt())
    print(memory.expand(namespace="assistant/user-1", memory_id=record.id).content)
```

## Use it with any LLM

EviCortex is model-agnostic. It ships two ways to give any model a long-term memory with
the same four tools (`memory_recall`, `memory_expand`, `memory_remember`, `memory_stats`):

- **An MCP server**, for Claude Desktop and Claude Code, OpenAI Codex, Gemini CLI, Kimi
  Code, Cursor, VS Code and other Model Context Protocol hosts:

  ```bash
  claude mcp add evicortex -- evicortex mcp --database ~/.evicortex/memory.db --namespace me
  codex mcp add evicortex -- evicortex mcp --database ~/.evicortex/memory.db --namespace me
  ```

- **Ready tool definitions** for function-calling APIs: OpenAI-format tools work with
  OpenAI, xAI Grok, DeepSeek, Moonshot Kimi, Mistral, Groq, OpenRouter and Ollama, and
  there are Anthropic (Claude) and Gemini formats too:

  ```python
  from evicortex import MemoryToolkit

  with MemoryToolkit.open("memory.db", namespace="assistant/me") as memory:
      tools = memory.tools("openai")   # or "anthropic", "gemini", "openai-responses"
      # ...send tools to the model, then for each tool call:
      result = memory.call_json(call.function.name, call.function.arguments)
  ```

The namespace is fixed by your application, never by the model, and `--read-only` /
`allow_write=False` removes the write tool. Setup for each app and provider is in
[Use EviCortex with any LLM](docs/integrations.md), with runnable scripts in
[examples/integrations](examples/integrations). These integrations make EviCortex easy
to plug in; they do not change the results in [What we measured](#what-we-measured).

## Project documents

- [Documentation home](docs/index.md)
- [Getting started](docs/getting-started.md)
- [Core concepts](docs/concepts.md)
- [API guide](docs/api-guide.md)
- [Use EviCortex with any LLM](docs/integrations.md)
- [Benchmarking guide](docs/benchmarking.md)
- [Frequently asked questions](docs/faq.md)
- [Architecture and invariants](docs/architecture.md)
- [Benchmark contract](docs/benchmark-contract.md)
- [Initial technology decision](docs/decisions/0001-local-first-python-sqlite.md)
- [Prototype A benchmark result](docs/results/prototype-a.md)
- [Prototype B semantic/extraction status and plan](docs/phase-b.md)
- [Prototype B diagnostic benchmark result](docs/results/prototype-b-diagnostic.md)
- [Phase C pinned semantic evaluation](docs/phase-c.md)
- [Phase C semantic smoke result](docs/results/prototype-c-semantic-smoke.md)
- [Phase D protocol: answer-level comparison against other systems](docs/phase-d.md)
- [Phase D result](docs/results/phase-d.md)
- [Releasing and Zenodo archiving](docs/releasing.md)

Contributions are welcome within the current research scope. Read
[CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request, report security issues as
described in [SECURITY.md](SECURITY.md), and see [LICENSE](LICENSE) for the MIT terms.

## Status

Prototype A, the diagnostic slice of Prototype B, and the pinned semantic Phase C path are
executable. In the latest verified
three-seed, 1,000-event-per-seed Prototype A sweep, EviCortex retrieved every required source
while using 40.6% fewer estimated context tokens than the mechanical lexical baseline. It
also used about 50.2% more compacted database space and had slower p50/p95 retrieval.

At 1,000 events, the Phase B hashing diagnostic gave EviCortex and the metadata-aware hybrid
the same supported-answer, temporal, and namespace scores. EviCortex used 34.6% fewer prompt
tokens, 14.7% fewer compacted database bytes, and lower retrieval p95 latency, but ingestion
was 2.05x slower. Both systems achieved only 1/3 retrieval-level abstention once partial-OOD
queries were added. These measurements diagnose the representation and implementation; they
are **not** evidence that EviCortex beats dense or production RAG.

The first real-encoder smoke used a pinned cached BGE model on three synthetic
LongMemEval-schema questions. Both systems retrieved all answerable gold sessions at rank 1,
both failed the single retrieval-level abstention, and EviCortex packed 199.0 estimated tokens
on average versus 211.7 for the hybrid comparator. This verifies wiring only: it is not the
official LongMemEval dataset, is far too small for a quality claim, and has no reader model.

Phase D compared EviCortex with Mem0, dense RAG, hybrid RAG, and BM25 at the answer level,
using one reader and a blinded judge on LoCoMo-10 and a 60-question LongMemEval-S sample.
EviCortex did not beat the baselines. On LoCoMo at a 4,000-token evidence budget it answered
66.7% of 297 sampled questions, against 66.3% for Mem0, 65.7% for dense RAG, and 65.0% for
hybrid RAG, all within the uncertainty; at 1,000 tokens it trailed Mem0 by 7 points. On the
LongMemEval-S sample it trailed dense RAG by 13 to 22 points. Giving the reader the full
conversation scored 73.1% on LoCoMo. EviCortex needed no LLM calls at ingestion, where Mem0
needed 3,011. See the [Phase D result](docs/results/phase-d.md) for the numbers, the places
EviCortex loses, and the claim boundaries.

EviCortex is now the project and Python namespace. This engineering rename is not formal
trademark clearance; that remains a separate requirement before a commercial release.

`recall` and `expand` accept `as_of` (what was true then) and `known_at` (what had been recorded
by then). Purging evidence limits what an earlier `known_at` view can recover; see the
[FAQ](docs/faq.md#does-as_of-show-what-the-system-knew-at-the-time).

## Citing EviCortex

If you use EviCortex in your research, please cite it. GitHub's **Cite this repository**
button (in the sidebar) gives APA and BibTeX entries generated from
[`CITATION.cff`](CITATION.cff). Every tagged release is archived on Zenodo.

- **All versions** (concept DOI, always resolves to the latest release):
  [10.5281/zenodo.24963227](https://doi.org/10.5281/zenodo.24963227)
- **Version 0.3.0:** [10.5281/zenodo.24963228](https://doi.org/10.5281/zenodo.24963228)

Cite the concept DOI unless you need to pin the exact version you used. See
[Releasing EviCortex](docs/releasing.md) for how releases and archives are produced.

```bibtex
@software{evicortex,
  title   = {EviCortex: evidence-preserving temporal memory for LLM applications},
  author  = {SV, Varun},
  year    = {2026},
  doi     = {10.5281/zenodo.24963227},
  url     = {https://github.com/Varun-SV/EviCortex}
}
```

## Research anchors

- [LongMemEval](https://arxiv.org/abs/2410.10813)
- [HippoRAG 2](https://arxiv.org/abs/2502.14802)
- [Zep temporal knowledge graph](https://arxiv.org/abs/2501.13956)
- [MemMachine](https://arxiv.org/abs/2604.04853)
- [H-Mem](https://arxiv.org/abs/2605.15701)
- [MemoryAgentBench](https://openreview.net/forum?id=DT7JyQC3MR)
- [Engram lifecycle review](https://pubmed.ncbi.nlm.nih.gov/37369721/)
