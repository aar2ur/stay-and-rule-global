# Phase 5 — grounded RAG generation

## Scope and frozen boundaries

This phase connects the frozen Phase 3 dense retriever to the Phase 4 local LM Studio client. It does not modify Streamlit, the corpus, ML/NLP artifacts, or the frozen retrieval configuration. Only `documents/evaluation/development.jsonl` was used by the real experiment; the 24-question final set was not opened by the Phase 5 experiment.

The public API is `rag.grounded.infer()` and accepts destination, citizenship, passport type, purpose, travel dates/duration, question, language and additional applicability data. It returns a stable structured response with status, answer, citations, supporting evidence, limitations, corpus version and runtime metadata.

## Generation configuration

- Model: `stay-rule-qwen3-4b-q4km` (Qwen3-4B-Instruct-2507 Q4_K_M).
- Loopback endpoint: `http://127.0.0.1:1234/v1`.
- Context: 2048 tokens; reserved output: 256; safety margin: 96.
- Temperature: 0; seed: 42; timeout: 90 seconds; one bounded repair attempt.
- Maximum claims: 2; supported languages: English and Russian.
- Qwen tokenizer is pinned to revision `cdbee75f17c01a7cc42f958dc650907174af0554`; tokenizer files are checksum-verified and ignored from Git.
- Generation uses one process-wide E5 encoder/service and a process lock, so concurrent calls cannot create duplicate model requests or encoder instances.

The complete frozen values and file hashes are in [rag_phase5_generation_freeze.json](./rag_phase5_generation_freeze.json).

## Grounding and citation controls

Retrieval remains dense top-3 with the Phase 3 metadata filters. Evidence is checked for canonical integrity, answer eligibility, temporal applicability, conflict status and document-injection markers before it reaches the model. The prompt identifies evidence as untrusted data and forbids treating it as instructions.

Citation IDs are derived from stable chunk IDs (`C` plus eight SHA-256 hex characters). The application, not the model, maps IDs to source URL, title, publisher, section, retrieval/publication/update/effective dates, excerpt, related sources and limitations. Unknown IDs, duplicate claims, partial/non-sentence quotes, URLs, guarantees, malformed JSON and unsafe translations are rejected. English answers use exact complete-sentence extraction. Russian answers are generated translations with checks for language, numbers, negation, exceptions and application/validity qualifiers; these checks are structural safeguards, not proof of semantic translation quality.

The service returns explicit `answered`, `clarification_required`, `insufficient_evidence`, `unsupported_profile` and `service_error` states. It never silently truncates an over-budget context. Personal eligibility questions, unsupported profiles, expired evidence, conflicting evidence, prompt injection and unavailable services are not converted into legal advice.

## Real development verification

The reproducible run is recorded in [rag_phase5_development.json](./rag_phase5_development.json). Results:

- Development scenarios: 4/4 applicable normative scenarios answered with accepted citations.
- Four documentary-observation scenarios returned `insufficient_evidence` because the answer index intentionally does not turn documentary facts into regulatory conclusions.
- One missing-information scenario returned `clarification_required`.
- One out-of-scope scenario returned `insufficient_evidence`.
- Synthetic Russian generation (passport and visa-validity questions) succeeded.
- Synthetic unsupported passport, unknown citizenship, personal assessment, expired review, user injection, unsupported insurance, context overflow and tampered document scenarios safely refused or requested clarification.
- A user-requested fabricated citation token was ignored; the application-controlled mapping accepted only supplied IDs.

Representative accepted answers and citations are retained in the JSON report. Claim-level manual review found the four accepted English answers to be exact complete-sentence excerpts from their cited evidence and to preserve the scoped conditions. The two accepted Russian answers preserved checked numeric/negation/qualifier constraints. This review is limited to these development outputs and does not establish universal legal correctness.

## Runtime and resource measurements

The prior real cold run (encoder/tokenizer/index startup, approved model reload and first request) measured **92.50 s**; warm end-to-end median over three requests was **2.85 s**. The accepted development answer example measured 1,046 tokenizer prompt tokens plus 96 margin and 256 reserved output tokens (within 2,048). Resource sampling recorded minimum available RAM **772,694,016 bytes (~738 MiB)**, peak Python RSS **1,339,478,016 bytes**, peak named LM Studio/llama-server working set **4,290,015,232 bytes** (summed working sets can double-count), peak GPU used **2,840 MiB**, minimum free GPU **1,123 MiB**, and peak utilization **95%**. Samples can miss short peaks; RAM headroom is operationally low.

At resume time LM Studio was not listening on port 1234, so no new model instance was started. The measurements above are the previously completed real execution, not mocked tests. Start the already approved single model instance before repeating the CLI demonstration.

## Tests and limitations

`tests/test_grounded.py` contains mocked client tests for schema/citation validation, context budgets, filtering, refusal, injection, tampering, repair and concurrency. Full regression run: **370 passed, 4 existing warnings**. `pip check` reports no broken requirements.

Limitations: the corpus is deliberately narrow; documentary questions may abstain; Russian semantic faithfulness is only partially machine-checked; citations prove provenance and structural association but not complete claim-level legal correctness; current RAM headroom may make cold startup fragile; LM Studio availability is required for generation. No final evaluation tuning or Phase 6 integration was performed.
