# Shared reader implementation plan

**Goal:** Make the reader input and token accounting comparable between EviCortex and the baseline in issue #8.

**Scope:** This increment provides a paired reader boundary. It does not run a model, change Phase C retrieval, or score answers.

- [x] Define one rendering, counting, and generating protocol with one input-token cap.
- [x] Exercise oversized passages, empty evidence, malformed input, and separate ranked lists.
- [ ] Connect a pinned stateless model and its native tokenizer/chat template to the pair runner.
- [ ] Connect Phase C evidence and controls, keeping labels isolated from the reader.
- [ ] Record held-out evaluation, provenance scoring, and paired statistics.

Start with a deterministic test reader. Use its exact prompt accounting as a contract for the model integration, not as a model quality result.
