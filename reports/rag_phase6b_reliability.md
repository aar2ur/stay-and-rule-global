# Phase 6B — targeted reliability improvements

## Preservation

The original Phase 6 raw evaluation, table, manual review and configuration remain unchanged in [rag_phase6_final_evaluation.json](./rag_phase6_final_evaluation.json), [rag_phase6_final_table.csv](./rag_phase6_final_table.csv), [rag_phase6_manual_review.md](./rag_phase6_manual_review.md) and [rag_phase5_generation_freeze.json](./rag_phase5_generation_freeze.json). Phase 6B is reported separately and is not an independent replacement for that evaluation.

## Root causes diagnosed

1. Clarification was previously driven mainly by explicit `personal` mode and a narrow English/Russian personal-intent regex. Topic-specific missing facts (arrival date, previous entries, accommodation type, supporting-document details) therefore reached the LLM.
2. The model sometimes selected a general rule even when the question requested an individual decision.
3. Russian generation occasionally changed or dropped numeric conditions. Existing numeric/negation/qualifier guards correctly rejected those outputs, but the repair prompt did not restate the required numeric facts.
4. The output validator checked language broadly but did not reject every unexpected Unicode script, allowing the Thai answer with an extraneous `每` character.

## Minimal changes

- Added deterministic `applicability_clarification()` before generation. It derives missing topic/profile fields from request intent and never uses evaluation IDs or exact question strings.
- Added `lodging_type`, `application_stage` and `document_details` to structured missing-information values.
- Added numeric facts to the one bounded Russian repair instruction.
- Added an unexpected-script/replacement-character guard for generated claim text.
- Added synthetic tests for personal applicability gates, general-question non-triggering and foreign-script rejection.
- Added separate [generation_config_phase6b.json](../rag/generation_config_phase6b.json) and [rag_phase6b_freeze.json](./rag_phase6b_freeze.json). The original Phase 5/6 configuration files were not overwritten.

## Development verification

The development-only run is [rag_phase6b_development.json](./rag_phase6b_development.json). Existing development answers remained evidence-bounded; synthetic context overflow now returns deterministic abstention, and injection/tampering/profile tests remain safe. No final question was used during development.

## Held-out evaluation

Twenty independently source-grounded scenarios were frozen before execution in [heldout_phase6b.jsonl](../documents/evaluation/heldout_phase6b.jsonl) and [heldout_phase6b_references.jsonl](../documents/evaluation/heldout_phase6b_references.jsonl). The freeze manifest was written before the run. Raw real-LLM results are in [rag_phase6b_heldout.json](./rag_phase6b_heldout.json).

- 20/20 scenarios executed with the local model.
- Exact status matches: **13/20**.
- Expected answerable: 16; actual answered 12, with two Russian numeric guard refusals and one deterministic accommodation clarification false positive.
- Expected clarification: 4; exact clarification 3. One accommodation question was answered generally, showing remaining language-gate weakness.
- Held-out median API latency: **2.26 s**.
- The held-out run was not repeated or tuned after inspection.

Manual review of the accepted held-out answers found the English claims and most Russian claims tied to the cited corpus summaries. The Portuguese accommodation answer was structurally accepted but visibly truncated, so it is recorded as a semantic limitation rather than counted as complete. Remaining Russian failures demonstrate that prompt repair alone is insufficient for full numeric reliability.

## Regression and integrity

- Full suite: **376 passed, 4 existing warnings**.
- `pip check`: clean.
- Pylance diagnostics: no errors in modified Python files.
- Frozen retrieval code/configuration and corpus checksums: unchanged.
- No ML/NLP/Streamlit changes, no corpus expansion, no commit/push/merge.

## Acceptance status and remaining limitations

The targeted improvements are implemented and independently evaluated, but they do not eliminate all failures. Clarification precision and Russian numeric translation remain below production reliability; Phase 6B therefore documents a measurable improvement path rather than claiming perfect correctness. Streamlit integration is intentionally not started.
