# LongMemEval-S import compatibility

The pinned official LongMemEval-S release contains 500 cases. The importer must not drop incompatible rows to produce a benchmark score.

- Keep physical session occurrences and ordering, even when source IDs repeat. Preserve the source ID for official session-level labels and a distinct stable occurrence identifier where needed internally.
- Treat session-level and turn-level labels independently. Preserve official abstention labels and represent non-string answers without using them to infer relevance.
- Keep validation strict for malformed data and document the scope of official-release compatibility.
- Verify synthetic edge cases and the complete checksum-pinned release. Report import completeness separately from model accuracy; do not commit the upstream data.

## Compatibility boundary

Only the byte-exact official S JSON opens the compatibility path, using the
existing SHA-256 allowlist. Renaming a file does not change its status.
Other input still uses the strict schema. Abstention cases retain their
published annotations but are excluded from answer-location metrics. Phase C
uses occurrence-qualified evidence IDs only in cases with repeated source
IDs, so existing IDs and tie-breaks remain unchanged elsewhere. Session scoring
continues to use the original source IDs.

## Verify an official download

From the repository root, point this command at the official
`longmemeval_s_cleaned.json` release:

```sh
PYTHONPATH=src python - /path/to/longmemeval_s_cleaned.json <<'PY'
import sys
from benchmarks.longmemeval import load_longmemeval

data = load_longmemeval(sys.argv[1])
print(data.sha256)
print(len(data.cases))
print(sum(len(case.sessions) for case in data.cases))
print(sum(len(s.turns) for case in data.cases for s in case.sessions))
PY
```

The expected digest is
`d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`.
Expect 500 cases, 23,867 physical session occurrences, and 246,750 turns.
Successful import does not measure retrieval quality or answer accuracy.
