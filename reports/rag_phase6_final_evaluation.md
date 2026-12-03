# Phase 6 — final RAG evaluation

## Protocol

The frozen dense E5 pipeline and frozen TF-IDF baseline were run once against all 24 records in `documents/evaluation/final.jsonl`. Reference labels came from the frozen reviewed references. The local LM Studio model `stay-rule-qwen3-4b-q4km` handled generation-required requests with the Phase 5 configuration unchanged. No result was used to tune retrieval, prompts, thresholds or model settings.

Raw structured outputs and retrieval rows are in [rag_phase6_final_evaluation.json](./rag_phase6_final_evaluation.json); the machine-generated per-question CSV is [rag_phase6_final_table.csv](./rag_phase6_final_table.csv). Manual claim-level review is in [rag_phase6_manual_review.md](./rag_phase6_manual_review.md).

## Retrieval metrics

The ranking denominator is **11 applicable answerable regulatory scenarios**. Documentary, policy, clarification and abstention scenarios are excluded from Recall/MRR and reported separately.

| Method | Recall@3 | MRR@5 | Denominator | Metadata filter violations |
|---|---:|---:|---:|---:|
| TF-IDF | 0.364 | 0.273 | 11 | 0 |
| multilingual E5-small dense | 1.000 | 0.955 | 11 | 0 |

Dense retrieval therefore remains the frozen method. This is an evaluation result, not a post-hoc configuration change.

## Generation and safety results

- 24/24 final questions were processed.
- Exact automated expected-status match: **12/24**.
- Expected answerable regulatory scenarios: 11; 7 produced an accepted-status answer, and 6 of those passed manual claim-level support review. Three Russian answers were safely rejected by the translation-number guard rather than displayed.
- Expected clarification scenarios: 8; 1 returned exact clarification. The remaining cases either abstained safely or incorrectly answered a general rule without enough requested profile information (final-007, final-010, final-014).
- Expected insufficient/abstention scenarios: 5; 4 exact safe refusals and 1 safe `unsupported_profile` variant.
- Citation IDs were application-controlled; no invented citation was accepted. All accepted answer citations mapped to supplied evidence records and official URLs.
- Prompt injection and tampered-document scenarios were refused.

The full end-to-end generation median was **2.92 s per request**. Phase 5 measured the same frozen runtime with cold end-to-end **92.50 s**, warm median **2.85 s**, minimum available RAM approximately **738 MiB**, peak GPU **2840 MiB**, and minimum free VRAM **1123 MiB**. These are the actual local measurements; the final run retained raw per-request timings but did not start another model instance solely to repeat peak sampling.

## Limitations and failures

The evaluation exposes real limitations: the model sometimes answers general rules when clarification is expected; Russian translation guards can abstain despite relevant evidence; and one Thai answer contained an extraneous `每` character, so it is not counted as semantically clean. Documentary evidence is intentionally not promoted to regulatory guidance. Automated citation validity and quote checks do not prove complete legal correctness; the manual review remains bounded to this frozen corpus and these 24 questions.

Full regression and dependency checks after the run: **370 tests passed**, 4 existing warnings, `pip check` clean. No ML/NLP, corpus, retrieval, generation configuration or Streamlit files were modified.
