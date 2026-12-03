# Stay & Rule Global — Final Project Summary

## Problem and target users

Stay & Rule Global is an educational country-aware travel assistant for students and travellers who need an approximate historical accommodation estimate, hotel-review sentiment classification and limited, source-grounded travel guidance. It supports Portugal, Kyrgyzstan, Turkey, France and Thailand.

The application is not a booking engine, live price service, immigration decision system or legal-advice service.

## System architecture

### ML accommodation estimate

- Dataset: Hotel Booking Demand, 119,390 historical records from two Portuguese hotels.
- Target: historical `adr` (average daily rate).
- Inputs: pre-booking hotel, date, stay, guest and meal features.
- Model: frozen XGBoost configuration 05, `random_state=42`.
- Country adjustment: separate World Bank ICP 2021 restaurant-and-hotel index heuristic, not a country-trained model.
- Output: historical EUR-equivalent nightly estimate, total estimate and adjustment factor.

Evidence: [model_card.md](./model_card.md), [ml/export_model.py](../ml/export_model.py), [price_adjustment.py](../ml/price_adjustment.py).

### NLP sentiment

- Dataset: 20,491 TripAdvisor hotel reviews from the verified Zenodo release.
- Processing: UTF-8/problem-byte handling, contact-pattern cleaning, duplicate/conflict handling and fixed seed 42.
- Model: TF-IDF features plus Logistic Regression.
- Safety behavior: empty, unsupported-language, uncertain and low-confidence inputs do not receive an unqualified label.

Metrics: accuracy **0.8434**, macro F1 **0.7113**, selective coverage **0.8612**, accepted-subset accuracy **0.8966**. Neutral-class F1 is approximately **0.421** and confidence is not calibrated.

Evidence: [nlp_experiment.md](./nlp_experiment.md), [tripadvisor_hotel_reviews.md](./dataset_cards/tripadvisor_hotel_reviews.md).

### RAG travel guidance

- Official-source corpus for five destinations.
- Metadata filtering by destination, citizenship, passport type, purpose and temporal applicability.
- Frozen multilingual E5-small dense retrieval with TF-IDF baseline.
- NumPy + SQLite local index.
- Local LM Studio Qwen3-4B-Instruct-2507 GGUF Q4_K_M.
- Application-controlled citation IDs, source URLs and excerpts.
- Deterministic clarification and safe abstention before or after generation.

The approved scope is ordinary passports and tourism. Special passports, work/study/residence routes, complete nationality tables and universal legal coverage are outside scope.

Evidence: [rag/retrieval_config.json](../rag/retrieval_config.json), [rag/generation_config_phase6b.json](../rag/generation_config_phase6b.json), [source_registry.json](../documents/source_registry.json).

## Evaluation results

### Retrieval

On 11 applicable answerable final scenarios:

| Method | Recall@3 | MRR@5 | Metadata violations |
|---|---:|---:|---:|
| TF-IDF | 0.364 | 0.273 | 0 |
| multilingual E5-small | **1.000** | **0.955** | 0 |

These are retrieval metrics only. They do not establish legal correctness or semantic answer quality.

### Generation and safety

- Original Phase 6: 24/24 scenarios executed; exact expected-status match **12/24**; 6/11 regulatory answers accepted by manual claim-level review.
- Phase 6B held-out set: 20/20 executed; exact expected-status match **13/20**.
- Russian numeric and qualifier guards safely reject some otherwise relevant outputs.
- Prompt-injection and tampered-document cases were refused in the tested scenarios.

Evidence: [rag_phase6_final_evaluation.md](./rag_phase6_final_evaluation.md), [rag_phase6_manual_review.md](./rag_phase6_manual_review.md), [rag_phase6b_reliability.md](./rag_phase6b_reliability.md).

## Known limitations

1. ML training data covers only two Portuguese hotels and does not provide validated international hotel-price accuracy.
2. ICP is a broad historical price-level index, not a live hotel-price source.
3. NLP confidence is not calibrated; neutral performance and off-topic handling are limited.
4. RAG coverage is narrow and evidence freshness requires re-review.
5. Retrieval success does not imply generation correctness.
6. Russian numeric translation guards can produce safe abstention.
7. Exact cross-environment tuning identity between local Python and Colab is not claimed.
8. Official-source redistribution rights vary; only permitted summaries/excerpts are retained.

## Future improvements

- Add independently licensed international hotel observations and validate the adjustment separately.
- Improve NLP calibration and topic/language detection.
- Expand official corpus coverage only after source, applicability and reuse review.
- Add systematic paraphrase-consistency and Kyrgyz-language evaluations.
- Add human-reviewed feature explanations if the course requires individual prediction explanations.
- Complete proposal, pitch, reflection and official Client Day submission materials.
