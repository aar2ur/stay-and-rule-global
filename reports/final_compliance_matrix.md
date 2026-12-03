# Final requirement compliance matrix

Status meanings: **Verified** is supported by repository evidence and tests; **Partial** has documented limitations; **Unverified** cannot be claimed because the original assignment slides or required evidence are absent.

| Requirement recorded in AGENTS.md | Status | Evidence | Gap or qualification |
|---|---|---|---|
| Public ML dataset with at least 3,000 records | Verified | [hotel dataset card](./dataset_cards/hotel_booking_demand.md), [model card](./model_card.md) | 119,390 historical records; only two Portuguese hotels. |
| Compare baseline, Random Forest and XGBoost | Verified | [ML notebook](../notebooks/ml_experiments.ipynb), [tuning table](./tuning_results.csv), [model card](./model_card.md) | Frozen config 05 was approved despite Colab selecting config 07; discrepancy is documented. |
| Beat baseline if possible and report actual metrics | Verified | [model card](./model_card.md) | Local MAE improvement 8.3033%; no international-price accuracy claim. |
| NLP or DL component | Verified | [NLP report](./nlp_experiment.md), [NLP card](./dataset_cards/tripadvisor_hotel_reviews.md) | Neutral-class performance is weak; confidence is uncalibrated. |
| RAG with cited documents | Verified | [RAG corpus card](./dataset_cards/official_travel_corpus.md), [Phase 6 raw evaluation](./rag_phase6_final_evaluation.json) | Coverage is narrow and official-source redistribution is restricted. |
| One Streamlit/Gradio application | Verified | [app.py](../app.py), [Phase 7 report](./rag_phase7_integration.md) | Four workflows browser-verified. |
| At least one combined ML + retrieved-document response | Verified | [Phase 7 report](./rag_phase7_integration.md), [app.py](../app.py) | ML value is programmatic and displayed separately from RAG. |
| Twenty RAG questions | Verified | [original final set](../documents/evaluation/final.jsonl), [Phase 6B held-out set](../documents/evaluation/heldout_phase6b.jsonl) | 24 original + 20 held-out scenarios; sets were kept separate. |
| Dataset cards with source, license, size, target, limitations and bias | Verified | [dataset cards](./dataset_cards/) | NLP primary Kaggle redistribution licensing remains unverified; Zenodo license is documented. |
| Reproducible Colab notebook | Verified | [ML Colab notebook](../notebooks/ml_experiments_colab.ipynb), [NLP Colab notebook](../notebooks/nlp_experiments_colab.ipynb), [Colab evidence](./colab_execution_evidence.md) | Exact tuning winner across local/Colab Python versions is not claimed. |
| Break log and fixes | Verified | [break log](./break_log.md) | Root cause of local/Colab tuning discrepancy remains unproven. |
| App, pitch and defense preparation | Partial | [README defense checklist](../README.md), [defense checklist](./final_defense_checklist.md) | A pitch deck/file is not present in the repository and team understanding cannot be verified automatically. |
| Prediction, explanation, sourced answer, abstention and invalid-input tests | Verified | [tests/](../tests/), [Phase 7 browser report](./rag_phase7_integration.md) | Explanation is limited to price breakdown, adjustment factor and evidence metadata. |
| Extreme valid input, prompt injection, off-topic/language and uncertain NLP tests | Verified | [test suite](../tests/), [Phase 6/6B reports](./rag_phase6_manual_review.md) | Paraphrase consistency and broad multilingual NLP generalization remain limited. |
| Every teammate can run the whole app | Unverified | Team roles documented in [README](../README.md) | This is a human/team-process requirement; no repository evidence proves it. |

## Explicit scope gaps

International live-price validation, universal immigration coverage, special passports, work/study/residence cases, complete nationality tables, legal advice, and exact cross-environment tuning identity remain outside the verified scope. The original assignment slides were not found in this repository, so no additional compliance claim is made.

Phase 8B UI language switching, citizenship selectors, totals, localized statuses and citation links are evidenced in [phase8b_ui_polish.md](./phase8b_ui_polish.md). The Russian numeric-translation abstention remains an explicit limitation.
