# Phase 12.6F.4 — Separate deployment RAG corpus

**Status:** implemented and locally verified on Windows, branch `feature/cloud-deployment`, base `65dd0b1`. **GO for local review of the cloud profile and its supported deterministic visa guidance. NO-GO for hosted rollout or Gemini generation with these sources.** This phase does not clear the model artifact rights or authorize uploading the academic corpus.

## Corpus and permission boundaries

[Cloud corpus v1](../cloud_corpus/v1.json) contains 13 independently written factual summaries, not translations or excerpts from the academic corpus or official pages. It records the agency, official URL, section, review date, citizenship, passport, purpose, conditions, exceptions and unsupported cases. The review date is **2026-12-06** and the applicability review expires **2027-01-05**; those dates are distinct from a known legal effective date, such as the **2026-09-15** start on the Thailand/Uzbekistan record. Dates outside the review period keep the existing last-known warning only where scope and legal dates permit it. No last-known answer substitutes for an absent nationality record or guesses the preceding rule.

| Use | Status for v1 | Basis and limits |
| --- | --- | --- |
| Store and index | Allowed for the project-authored summary and minimal official-source metadata | No saved source pages, third-party translations, graphics, or copied evidence excerpts. Does not authorize storing the underlying documents on the deployment host. |
| Display | Allowed for the project-authored summary with attribution, scope and links | Label summaries as project annotations rather than official quotations. The [EUR-Lex legal notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en#copyright) generally allows reuse of legal documents unless stated otherwise; EU-owned consolidations and editorial content are CC BY 4.0, with source credit and indication of changes. The [French ministry legal notice](https://www.diplomatie.gouv.fr/fr/mentions-legales) describes its Licence Ouverte 2.0 and exceptions; the project uses an attributed factual summary rather than relying on a blanket grant. Other included material is limited to independently expressed facts and links, not a claim of a license for the publisher’s pages. |
| External processing | **Not approved for any of the 13 records** | Source reuse, provider submission and provider retention are separate decisions. The existing approval registry remains empty. In the cloud profile, even a matching registry digest alone cannot approve a v1 record. The service abstains before token counting, generation or repair. |

## Coverage and exclusions

The supported profile is an ordinary passport and short tourism, subject to each source's scope and conditions. No visa outcome is implied for a citizenship absent from the reviewed list.

| Destination | Records | Supported scope and official basis |
| --- | ---: | --- |
| France | 4 | For Kyrgyz, Thai and Indian citizenship: visa required as a general rule for short tourist entry to European France; [Regulation (EU) 2018/1806, Article 3 and Annex I](https://eur-lex.europa.eu/eli/reg/2018/1806/2025-12-30/eng) are read together. Other records cover [Schengen passport and stay conditions](https://eur-lex.europa.eu/eli/reg/2016/399) and the narrower [private/family accommodation certificate](https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000042777189), not a general obligation for hotel guests. |
| Portugal | 3 | Same citizenship-specific external-border visa rule plus the Schengen travel-document and rolling 90-in-180-day conditions. |
| Kyrgyzstan | 1 | French ordinary passports only: [French consular travel advice](https://www.diplomatie.gouv.fr/fr/information-par-pays/kirghizstan/conseils-aux-voyageurs-entree-sejour) describes short visa-free tourism up to 30 days and a 30-day gap after using all 30 days. The source is consular guidance, not the Kyrgyz primary legal text or evidence for other citizenships. |
| Türkiye | 3 | [MFA country list](https://www.mfa.gov.tr/visa-information-for-foreigners.en.mfa): visa exemption for Kyrgyz, French and Portuguese ordinary passports up to the stated limit; Indian ordinary passports need a visa, with a conditional e-Visa route. The [general 90-in-180 limit](https://www.mfa.gov.tr/general-information-about-turkish-visas.en.mfa) qualifies the short exemption. The [general passport-validity record](https://www.mfa.gov.tr/passport-validity-requirements-while-entering-turkey-in-accordance-with-law-on-foreigners-and-international-protection.en.mfa) explicitly excludes French/Portuguese special-document cases; no eligibility claim is made for those exceptions. |
| Thailand | 2 | Uzbek ordinary passports require a visa before travel under the [Thai Embassy's revised scheme](https://moscow.thaiembassy.org/en/publicservice/revision-of-thailand-s-visa-exemption-and-visa-on-arrival-schemes?page=5d843dbc15e39c1abc005882). [Immigration Act §38](https://test.immigration.go.th/?page_id=2577) supports the host's 24-hour accommodation reporting duty, not filing instructions or a tourist filing duty. |

Academic record IDs not copied as standalone records:

- **France/Portugal:** `fra-eu-no-guarantee`, `prt-eu-no-guarantee` (deterministic answers still say admission is not guaranteed); `prt-eu-accommodation-application` (no case-specific application or hotel-proof conclusion carried forward).
- **Kyrgyzstan:** `kgz-annex1-selected-visa-free`, `kgz-evisa-passport-application`, `kgz-fra-passport`, `kgz-registration-selected-30d` (the adopted consular evidence supports the French short-stay conclusion, not a broad annex mapping, e-Visa document checks or registration exemptions).
- **Türkiye:** `tur-france-portugal-passport-exceptions` (official exceptions exist, but v1 declines individual eligibility rather than handling document variants); `tur-short-stay-global-cap` (the cap is included in the verified short-exemption record rather than maintained separately).
- **Thailand:** `tha-exempt-passport` and `tha-exempt-selected-30d` (no confirmed current official country-by-country mapping used in v1). `tha-tm30-host` survives only as the narrower §38 host obligation, without a form or filing workflow claim.

These are scope decisions for v1, not declarations that the omitted sources are unlawful to use. A local spot check found zero shared exact 10-word windows between the v1 summaries and the academic evidence excerpts; this is a copying check, not a rights determination.

## Profiles and reproducible index

`RAG_CORPUS_PROFILE=academic` is the unchanged default; `RAG_CORPUS_PROFILE=cloud` selects only the separate cloud source registry and index. Set it in the server environment or Streamlit Secrets (environment wins). An absent, stale, corrupt or mismatched index fails closed; there is no fallback to the other corpus. Visa conclusions are selected locally from exact reviewed records, bound to the complete cloud record digest; deterministic output requires no provider call. Citation/numeric checks, applicability and abstention remain in place. Existing LM Studio and Gemini model configuration are unchanged. The release entrypoint and the old academic provisioning manifest are unchanged and must not be used to deploy this profile yet.

With the existing dependencies and pre-provisioned pinned encoder, build once into the empty default cloud directory:

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
python -m rag.cli build --profile cloud --as-of 2026-12-06
python -m rag.cli verify --profile cloud
```

The index uses the same multilingual E5-small revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`, existing prefixes, pooling and L2 normalization. Measured: 13 vectors, 384 dimensions, float32; **90,630 bytes** for the three index files. It was generated under the Git-ignored `data/processed/rag_index_cloud_v1/`; nothing was uploaded.

| File | Local SHA-256 |
| --- | --- |
| [Cloud source and summaries](../cloud_corpus/v1.json) | `4c931fe6bf345410468e4a1568af8a56ce436a224c943ce587c75cd2f0638d74` |
| Cloud vectors | `25c7e51ab3dc3194e37340fa167539f3684c9e22d660cbdffabf9515893d9788` |
| Cloud evidence SQLite | `e6f4d9a83124f66e48e47650e58f7be3d66e6aed246420d3a7b0c44684bb74e0` |
| Frozen academic vectors | `640f99ed8cc8b72ae94de925b6a1371b43b39efd7c7be4e45f32d1d82ce9e504` |
| Frozen academic evidence SQLite | `f3fc9619efbf1b1715a3ff4a257584f5406449156ab3ed51d2a7825fc3faf418` |
| XGBoost joblib | `896a7b0c20f3c6c9ac7886b072c9062af09949f38d5283944432502d2f26f23f` |
| Sentiment joblib | `04689a8b4ba30f40a6c0239eba0ba71d543878efce93c20bd66b697356fda586` |

Both manifests verified locally; the [portfolio artifact manifest](../deploy/artifact_manifest.json) verified against local files. The frozen corpus and evaluation files were unchanged.

## Retrieval comparison and regression

Measured using the existing offline E5 encoder and the unmodified [frozen questions and academic references](../documents/evaluation/README.md). Dense top 3, same review date (2026-12-06) and supplied travel dates. “Gold hit” means at least one academic reference record ID in the top 3 among answerable regulatory questions with IDs; it penalizes deliberate exclusions and some replacements, and is not a judgment that a retrieved passage answers the question. “Changed” compares retrieval status plus ordered candidate IDs. No generation was evaluated in this comparison.

| Set | Questions | With candidates, academic → cloud | Academic-reference hit, academic → cloud | Changed | Inapplicable retrieved records, academic / cloud |
| --- | ---: | ---: | ---: | ---: | ---: |
| Development | 10 | 4 → 1 | 4/4 → 1/4 | 4 | 0 / 0 |
| Final | 24 | 21 → 17 | 11/11 → 8/11 | 20 | 0 / 0 |
| Held-out Phase 6B | 20 | 19 → 18 | 15/16 → 8/16 | 17 | 0 / 0 |

Losses include Kyrgyz registration and e-Visa document guidance. A candidate is not a supported answer; the hosted generation gate further narrows the answerable set. A separate real-E5 regression verified that a Kyrgyz tourist asking about France receives the deterministic visa-required answer with the official source. [Cloud regression tests](../tests/test_cloud_corpus.py) also exercised the five destinations, required/exempt/conditional outcomes, unrelated citizenship, unsupported passports, Russian last-known warnings, Thai pre-effective dates, prompt injection, index isolation and refusal before mocked provider calls. No Gemini requests were sent.

- **Python:** 528 passed, 1 skipped. Actual local E5 tests enabled. The skipped test requires the absent pinned Qwen tokenizer; nothing was downloaded. Four expected ML extrapolation warnings came from the existing extreme-input test.
- **JavaScript lifecycle, pip check and git diff --check:** passed. Native Linux, real Gemini and live Cloud startup were not executed.

## Next release gates

1. Re-review applicability before enabling any hosted profile, particularly the Thai exemption list, Kyrgyz registration and the France/Portugal document exceptions for Türkiye. Add any new evidence in a new reviewed corpus version, not by changing the academic corpus.
2. Retain deterministic-only coverage until specific, documented external-processing approvals exist; verify provider and privacy terms for the release audience before enabling generation.
3. Obtain the ML/NLP hosting confirmations in the [model provenance report](phase12_6f3_model_provenance.md); provision only authorized, checksum-verified artifacts.
4. Prepare a cloud-only source/bundle allowlist and update deployment provisioning to verify the cloud index rather than the old academic bundle. Verify native Linux build/startup without checking out or processing unapproved academic materials.

No public release authorization, full functional parity or Linux validation is claimed.
