# LongMemEval-S import compatibility

The pinned official LongMemEval-S release contains 500 cases. The importer must not drop incompatible rows to produce a benchmark score.

- Keep physical session occurrences and ordering, even when source IDs repeat. Preserve the source ID for official session-level labels and a distinct stable occurrence identifier where needed internally.
- Treat session-level and turn-level labels independently. Preserve official abstention labels and represent non-string answers without using them to infer relevance.
- Keep validation strict for malformed data and document the scope of official-release compatibility.
- Verify synthetic edge cases and the complete checksum-pinned release. Report import completeness separately from model accuracy; do not commit the upstream data.
