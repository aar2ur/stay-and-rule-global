# Phase 12.6F.5 — Cloud profile integration

Validated on Windows with the existing Python 3.12.10 environment and local artifacts on `feature/cloud-deployment`. No dependencies, models or datasets were installed or fetched, and no real Gemini requests were made.

## Configuration and artifact checks

- Local execution via [app.py](../app.py) still defaults to `academic` and LM Studio when unconfigured.
- The [cloud entrypoint](../deploy/streamlit_app.py) now requires explicit `RAG_CORPUS_PROFILE=cloud` as well as the existing Gemini provider setting and `PORTFOLIO_ENABLED=true`. Absent or academic configuration stops before provisioning or loading the app. The [Secrets template](../deploy/secrets.example.toml) selects cloud explicitly but remains **disabled** and contains no key.
- The [provisioning manifest](../deploy/artifact_manifest.json) now pins the three exact members of `data/processed/rag_index_cloud_v1/`, not the academic index. The existing exact archive allowlist rejects a bundle with academic index paths. Local verification passed for both indexes and the cloud manifest, including both original joblibs and pinned E5 artifacts; the frozen corpus and original models were not changed.
- The default-service tests use an absent index and a corrupted temporary copy of the cloud vectors (correct size, wrong digest). Both fail without attempting to open academic sources. Streamlit entrypoint tests cover disabled startup and explicit profile selection with provisioning stubbed. No real bundle delivery was tested.

## Observed in a local browser

The same Streamlit app was run on localhost using the cloud profile, pinned local E5, and empty API-key variables. The browser exercised the JavaScript workspace and real local models; it did not enable the release entrypoint.

| Workflow | Actual result |
| --- | --- |
| Hotel Price Prediction | Portugal, two adults, one night: €86.27 nightly and total; historical estimate disclaimer shown. |
| Multi-review Sentiment | Entered two synthetic English reviews sequentially. Both classified, one positive and one negative; aggregate 50/100 with individual confidence scores. |
| Travel & Regulations, EN | Kyrgyz citizen, ordinary passport, tourism in France, 2026-12-20: applicable guidance, visa required. The travel date and evidence review date (2026-12-06) were shown separately. The citation linked to the [official consolidated regulation](https://eur-lex.europa.eu/eli/reg/2018/1806/2025-12-30/eng), with Article 3 and Annex I explained together. |
| Travel & Regulations, RU | Same profile for 2030-06-15: Russian visa conclusion marked last-known, localized warning that applicability is unverified, separate dates and the same official citation. |
| Travel & Regulations, unapproved evidence | Türkiye passport-validity question: insufficient evidence for an answer because the relevant sources are not approved for external processing. No citation or regulatory conclusion presented. |
| Combined, supported | France, 2027-01-05 to 2027-01-06: €144.78 estimate and cited last-known visa guidance. Check-out falls outside the review window. |
| Combined, unsupported | Kyrgyz citizen asking about Thailand for 2026-12-20 to 2026-12-21: €39.16 estimate remained visible with no visa determination or citation. The existing generic future-date copy does not distinguish an unsupported profile from a review-date gap; it does not claim legal expiry or invent an outcome. |

The no-transmission regression additionally supplies matching mock registry digests and asserts zero calls on the provider mock. This is distinct from the browser's keyless check and is not a live Gemini test.

## Validation and release handoff

- Both index verifiers, local provisioning-manifest verification, JavaScript request lifecycle, `pip check`, and `git diff --check` passed.
- Python: **535 passed, 1 skipped** with offline E5 tests enabled. The only skip was the existing optional Qwen tokenizer test; no download was made. Four expected extrapolation warnings came from the existing extreme-input ML test.
- **Ready for selective Git staging after approval:** Phase 12.6F.4 corpus/profile source, tests and report, plus this phase's entrypoint, checksum manifest, Secrets template, regressions and report. Do not stage generated indexes, model binaries, real Secrets, or unrelated CI drafts. No staging or deployment was performed.
- **Not ready for deployment:** model hosting confirmations, an authorized cloud-only source/bundle, and native Linux startup and provisioning validation are still pending. External processing remains disabled for every cloud record; the cloud profile does not provide full academic retrieval or generation parity.
