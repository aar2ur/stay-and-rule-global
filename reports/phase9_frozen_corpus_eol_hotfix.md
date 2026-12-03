# Frozen corpus EOL reproducibility hotfix

Date: 2026-12-03
Branch: `fix/frozen-corpus-eol`
Base: `daaf3bd22be035e5fdc60f9bf8047e28ce17ae5d`

## Root cause

The frozen manifest stores CRLF hashes for protected JSON/JSONL payloads and an LF hash for `documents/.gitattributes`. The nested attribute file previously forced JSON/JSONL to LF, so a Windows checkout with `core.autocrlf=true` produced LF working-tree bytes and failed manifest validation. Retrieval then rejected the generated index as stale because its corpus hashes no longer matched.

## Repository fix

- Root `.gitattributes` now marks `documents/.gitattributes` as `-text`, preserving its LF bytes.
- `documents/.gitattributes` now explicitly uses `eol=crlf` for JSON/JSONL and `eol=lf` for Markdown.
- Only the corresponding `documents/.gitattributes` manifest entry changed: old `5d9f13602253ebbee067612ff7bff1dd757451aea8731c3fd7cdf3ca88821f2f`; new `cd1b75ec765f9d50118f6aded384a56a340e3aa83c81c99910d46d4a7d0e3dc5`. The change records the attribute-policy bytes required by the approved fix; corpus, questions, references and source content were not changed.

## Fresh-checkout verification

An isolated temporary repository was created without `.git/info/attributes` overrides. Fresh clones were tested with `core.autocrlf=true`, `false` and `input`. Each produced **0 manifest checksum mismatches**. The `.gitattributes` file stayed LF; protected JSON/JSONL files stayed CRLF; Markdown stayed LF.

## Index and regression verification

- Existing 24-row index loaded after corpus verification.
- A new ignored rebuild produced 24 rows and loaded successfully with the frozen E5-small revision/configuration.
- Full regression: **378 passed, 4 warnings**.
- `.venv` `pip check`: clean.
- `git diff --check`: clean.

No ML, NLP, retrieval, generation, UI, corpus content or historical evaluation evidence was modified.
