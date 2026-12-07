# Shared reader implementation plan

**Goal:** Make the reader input and token accounting comparable between EviCortex and the baseline in issue #8.

**Scope:** This increment provides a paired reader boundary. It does not run a model, change Phase C retrieval, or score answers.

- [x] Define one rendering, counting, and generating protocol with one input-token cap.
- [x] Exercise oversized passages, empty evidence, malformed input, and separate ranked lists.
- [x] Connect a pinned stateless model and its native tokenizer/chat template to the pair runner (`benchmarks/transformers_reader.py`).
- [x] Connect Phase C evidence plus no-memory and oracle controls, keeping labels isolated from the compared systems (`benchmarks/run_equal_budget.py`).
- [x] Provenance scoring, refusal precision/recall and paired statistics (`benchmarks/answer_scoring.py`).
- [x] Frozen dev/held-out protocol with pins checked before a held-out run (`benchmarks/protocols/equal-budget-v1.json`).
- [ ] Choose and pin the reader on dev, freeze the protocol, and record the held-out run.

Start with a deterministic test reader. Use its exact prompt accounting as a contract for the model integration, not as a model quality result.
