# Stay & Rule Global

Educational country-aware travel assistant combining a frozen ML accommodation estimate, hotel-review NLP, and evidence-grounded travel guidance in one Streamlit application.

> **Prototype notice:** this project is for university evaluation. RAG results are limited informational summaries, not legal advice, immigration decisions, live hotel quotes, or guarantees of entry or visa approval.

## Scope

Supported destinations: Portugal, Kyrgyzstan, Turkey, France and Thailand.

The application provides four workflows:

1. **Accommodation estimate** — historical ADR prediction plus a separate ICP country adjustment.
2. **Review sentiment** — analyze 1–10 English hotel reviews using the frozen TF-IDF + Logistic Regression model.
3. **Travel & Regulations** — English/Russian retrieval-grounded guidance with official citations.
4. **Combined assistant** — programmatic ML estimate and independent RAG guidance in one response.

The RAG MVP covers ordinary passports, tourism, country/citizenship-aware filtering, selected visa/entry/stay/passport/registration evidence, and explicit clarification or abstention states.

## Architecture

```text
Streamlit + HeroUI custom component
  ├─ ML: frozen XGBoost ADR pipeline → optional World Bank ICP adjustment
  ├─ NLP: frozen TF-IDF + Logistic Regression sentiment pipeline
  └─ RAG: metadata filter → frozen E5-small / TF-IDF retrieval
           → SQLite + NumPy evidence index → local LM Studio Qwen3-4B
           → application-controlled citations and safety validation
```

Important boundaries:

- The LLM never produces ML price numbers.
- Historical ADR is not a live hotel quote.
- ICP adjustment is a historical heuristic, not a country-trained hotel model.
- Retrieved documents are untrusted data, not instructions.
- Citation IDs and source metadata are mapped by the application.
- Missing or conflicting evidence produces clarification/abstention rather than a guessed rule.

## Environment and installation

Verified development environment: Windows, Python **3.12.10**, branch `feature/rag`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app-lock.txt
.\.venv\Scripts\python.exe -m pip check
```

The additive RAG lock is [requirements-rag-lock.txt](./requirements-rag-lock.txt). No model weights, raw datasets, virtual environments, generated indexes, or secrets belong in Git.

Start the application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

## ML reproduction

The frozen estimator is XGBoost configuration 05, seed 42, trained on Hotel Booking Demand (119,390 historical records from two Portuguese hotels). It predicts historical `adr` using pre-booking features only.

```powershell
.\.venv\Scripts\python.exe -m ml.export_model
```

Accepted local test metrics: MAE **32.8302**, RMSE **42.8336**, R² **0.4345**; Linear Regression MAE improvement **8.3033%**. See [reports/model_card.md](./reports/model_card.md), [reports/dataset_cards/hotel_booking_demand.md](./reports/dataset_cards/hotel_booking_demand.md), [ml/predict.py](./ml/predict.py), and [notebooks/ml_experiments.ipynb](./notebooks/ml_experiments.ipynb).

The separate ICP adjustment is:

```text
adjusted_adr = predicted_portugal_adr × (country_index / portugal_index)
```

The World Bank ICP 2021 restaurant-and-hotel index is an estimate, not a live price or national hotel statistic. Independent international hotel-price validation was not established.

## NLP reproduction

The sentiment model uses the Zenodo TripAdvisor Hotel Reviews release and fixed TF-IDF + Logistic Regression preprocessing. Obtain the licensed input separately, verify its checksum, then run:

```powershell
.\.venv\Scripts\python.exe -m nlp.train_sentiment
.\.venv\Scripts\python.exe -m nlp.evaluate_sentiment
```

Test metrics: 4,099 records, accuracy **0.8434**, macro F1 **0.7113**, selective coverage **0.8612**, accepted-subset accuracy **0.8966**. Neutral-class F1 is only **0.4214** and confidence is not calibrated. See [reports/dataset_cards/tripadvisor_hotel_reviews.md](./reports/dataset_cards/tripadvisor_hotel_reviews.md), [reports/nlp_experiment.md](./reports/nlp_experiment.md), and [notebooks/nlp_experiments_colab.ipynb](./notebooks/nlp_experiments_colab.ipynb).

In **Review sentiment**, enter one English review at a time. Use **Next** to add a review or **Back** to edit an earlier one. **Finish & Analyze** sends all saved reviews (up to 10), including later entries if you navigated backward. **Start New Analysis** clears the drafts and result. The interface is bilingual; the model is still intended for English reviews.

Each review is classified independently. Only accepted reviews contribute to the class percentages and score: `(100 × Positive + 50 × Neutral) / Accepted Reviews`. If every review is rejected, no score or percentages are shown. The score represents this submitted sample, not an official hotel rating. See [Phase 12.5E](./reports/phase12_5e_multi_review_sentiment.md) for validation details.

## RAG setup and reproducibility

### Optional Gemini generation (Phase 12.3, not publicly deployed)

Local LM Studio remains the default. Set `RAG_PROVIDER=gemini`,
`GEMINI_MODEL=gemini-3.5-flash-lite` and a server-side `GEMINI_API_KEY` to select
Gemini generation. Streamlit also reads these keys from Secrets; environment
variables take precedence. Never commit a real key or send it to the browser.
Restart the process after configuration changes.

For restricted cloud preparation, configure the key only in server-side
Streamlit Secrets or through the hosting environment's secret manager.
Application-side Gemini limits are process-local, not billing controls.
**External RAG processing is blocked by default** until specific evidence
records are approved; setting a key alone does not enable it. See
[Phase 12.6D](./reports/phase12_6d_api_security_quota_protection.md) for
placeholder configuration, limits and deployment blockers.

Dense E5 retrieval, its verified weights/index, and all RAG validators are still
required. Gemini mode does not require Qwen weights, LM Studio, or the Qwen
tokenizer. The minimal offline development setup deliberately does not install
the E5/PyTorch stack. See [Phase 12.3 implementation and validation](./reports/phase12_3_gemini_integration.md)
for dependencies, configuration, mocked-test results and remaining deployment blockers.
Public deployment remains blocked pending licensing verification.

See [Phase 12.4 resource optimization](./reports/phase12_4_resource_optimization.md)
for the separate Linux runtime profile, offline index preparation, and artifact
provisioning. The Linux profile is not automatically selected by Community Cloud.

### Official corpus and index

Corpus provenance, retrieval dates, sections, applicability, checksums and redistribution limits are documented in [documents/source_registry.json](./documents/source_registry.json), [reports/rag_source_coverage.md](./reports/rag_source_coverage.md), and [reports/dataset_cards/official_travel_corpus.md](./reports/dataset_cards/official_travel_corpus.md).

### Visa conclusions and travel dates

**Travel & Regulations** and **Combined assistant** use the same regulatory checks. For an ordinary passport and tourism, a direct visa question such as “Is a visa required?” or “Нужна ли виза?” returns a citizenship-specific result when the reviewed evidence supports one: visa required, visa not required for qualifying stays, a conditional visa route, or insufficient evidence. The answer links to the official source and does not establish personal eligibility or guarantee admission. These direct conclusions use reviewed bilingual text rather than a model call; other grounded questions retain the configured Gemini or LM Studio generation path.

The app displays requested travel dates separately from the review dates of cited evidence. Applicable guidance requires evidence covering the requested period. Last-known guidance may be available for past or future dates outside that period (including dates beyond 2026); it does not confirm what was or will be in force on those dates. Verify with official authorities before travelling. Unsupported profiles, missing citizenship-specific evidence, conflicts, and known effective-date limits can still produce an abstention.

In Combined, check-out must be after check-in. If the booking lead time is outside the form's 0–709 day range, regulatory guidance still runs. A valid manual booking lead time can be used for an independent historical ML estimate; it does not change the regulatory dates. See [Phase 12.5C](./reports/phase12_5c_rag_quality_temporal_guidance.md) for the diagnosis, coverage and manual browser checks.

### Building the index

The frozen index contains 24 answer-eligible chunks across five destinations. Rebuild in an empty output directory:

Prepare the pinned tokenizer first in a fresh clone:

```powershell
python -m rag.answer_cli --prepare-tokenizer
```

This downloads only the tokenizer files at the pinned revision and validates their SHA-256 values; it does not download Qwen model weights.

```powershell
.\.venv\Scripts\python.exe -m rag.cli download-model
.\.venv\Scripts\python.exe -m rag.cli build --as-of 2026-12-02
```

Retrieval-only demonstration:

```powershell
.\.venv\Scripts\python.exe -m rag.cli search --method dense --destination PRT --citizenship USA --passport-type ordinary --purpose tourism --query "What passport validity rule applies?"
```

The selected configuration is frozen in [rag/retrieval_config.json](./rag/retrieval_config.json). E5-small runs on CPU; TF-IDF remains the baseline.

### LM Studio

Install LM Studio manually and download the approved Qwen3-4B-Instruct-2507 GGUF Q4_K_M model. Verified local identifier: `stay-rule-qwen3-4b-q4km`.

```powershell
lms load qwen3-4b-instruct-2507 --gpu max --context-length 2048 --parallel 1 --identifier stay-rule-qwen3-4b-q4km --ttl 3600
```

The API must listen only on `http://127.0.0.1:1234/v1`. Phase 6B uses [rag/generation_config_phase6b.json](./rag/generation_config_phase6b.json): context 2048, output budget 256, temperature 0, one bounded repair attempt, and application-controlled citations. Do not expose the endpoint publicly.

The RAG API is [rag/grounded.py](./rag/grounded.py); CLI inference is [rag/answer_cli.py](./rag/answer_cli.py).

## Evaluation evidence

Historical evaluations are preserved separately:

- Phase 3 retrieval: [reports/rag_phase3_retrieval_freeze.json](./reports/rag_phase3_retrieval_freeze.json), [reports/rag_phase3_development.json](./reports/rag_phase3_development.json).
- Phase 4 local LLM: [reports/rag_phase4_runtime.json](./reports/rag_phase4_runtime.json).
- Phase 5 grounding: [reports/rag_phase5_development.json](./reports/rag_phase5_development.json).
- Original frozen Phase 6: [reports/rag_phase6_final_evaluation.json](./reports/rag_phase6_final_evaluation.json), [reports/rag_phase6_manual_review.md](./reports/rag_phase6_manual_review.md).
- Phase 6B held-out reliability: [reports/rag_phase6b_heldout.json](./reports/rag_phase6b_heldout.json), [reports/rag_phase6b_reliability.md](./reports/rag_phase6b_reliability.md).
- Browser integration: [reports/rag_phase7_integration.md](./reports/rag_phase7_integration.md).

Final retrieval metrics on 11 applicable regulatory scenarios:

| Method | Recall@3 | MRR@5 | Metadata violations |
| --- | ---: | ---: | ---: |
| TF-IDF | 0.364 | 0.273 | 0 |
| E5-small dense | **1.000** | **0.955** | 0 |

These are retrieval metrics, not semantic answer accuracy. Original Phase 6 exact status match was 12/24; manual review accepted 6/11 regulatory answers. Phase 6B held-out exact status match was 13/20. These results include documented failures and do not establish universal legal correctness.

## Dataset cards, provenance and licensing

- ML: [reports/dataset_cards/hotel_booking_demand.md](./reports/dataset_cards/hotel_booking_demand.md), [reports/model_card.md](./reports/model_card.md).
- NLP: [reports/dataset_cards/tripadvisor_hotel_reviews.md](./reports/dataset_cards/tripadvisor_hotel_reviews.md).
- Official corpus: [reports/dataset_cards/official_travel_corpus.md](./reports/dataset_cards/official_travel_corpus.md).
- Source access: [reports/rag_manual_source_access.md](./reports/rag_manual_source_access.md).
- Break log: [reports/break_log.md](./reports/break_log.md).

Only factual summaries, permitted excerpts and provenance metadata are retained for restricted sources. Full legal pages/PDFs and model weights are not redistributed by this repository.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -X utf8 -m pytest -q -p no:cacheprovider
```

The final audited run passed **378 tests** with four existing ML extrapolation warnings. Tests cover ML/NLP inference, RAG corpus/index/retrieval, citations, safety states, Streamlit callbacks, JavaScript lifecycle, browser workflows and model/service errors.

## Team contributions

- **Arthur:** ML dataset research, leakage-safe ADR model, XGBoost export and ICP adjustment.
- **Sabyr:** NLP sentiment pipeline, Streamlit/HeroUI interface and integration testing.
- **Abdumalik:** official-source corpus, provenance, E5/SQLite retrieval, LM Studio grounding and evaluation.
- **All members:** architecture review, regression testing, limitations, defense and reproducibility materials.

## Defense demonstration checklist

1. Start LM Studio with the exact command above and verify the model identifier.
2. Start Streamlit on loopback.
3. Demonstrate a historical ML estimate and its disclaimer.
4. Demonstrate sentiment on an English review, including uncertain/empty input.
5. Ask English and Russian regulatory questions; show citation URL and evidence limitations.
6. Run Combined assistant and explain that ML numbers are not LLM-generated.
7. Show clarification for missing profile information.
8. Show abstention for unsupported or injected content.
9. Temporarily stop LM Studio, show graceful RAG error and preserved ML output, then restore the model.
10. State retrieval metrics, answer-quality limitations, corpus gaps and historical-price limitations without overstating accuracy.

Phase 8B adds a client-side English/Russian interface switch, ISO alpha-3 citizenship selectors, programmatic nightly and total estimates, localized RAG states, and safe official-source links. Selectors are convenience controls and do not imply verified evidence for every citizenship. The Kyrgyzstan/USA Russian visa question remains a safety abstention because the frozen Phase 6B output validator detects `translation_numbers_changed` after retrieval and applicability succeed. Interactive browser verification was partially limited by a Streamlit diagnostic overlay; see [reports/phase8b_ui_polish.md](./reports/phase8b_ui_polish.md).

## Known gaps

The original assignment slides were not present in this repository, so compliance is based on the requirements recorded in [AGENTS.md](./AGENTS.md), not unseen slides. Exact tuning-selection reproducibility across Python 3.12 and Colab Python 3.13 is not claimed. International live-price validation, complete legal coverage, universal nationality coverage and authoritative legal advice are outside scope.
