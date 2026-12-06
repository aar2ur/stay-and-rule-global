# Phase 12.7C — Targeted resolution for the full release

**Decision:** keep the full release as the only deployment target. This phase implements controlled Gemini inputs and verifies them offline. **No production record was approved for transmission and no sentiment artifact was cleared for upload.** The optional Phase 12.7 fallback was not deployed.

## Gemini: six candidate records, no production approvals

The [EUR-Lex reuse notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en#copyright) generally permits reuse of published legal documents, except where otherwise indicated. For EU-owned consolidations/editorial content it specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en), including attribution and identifying changes. The six [cloud annotations](../cloud_corpus/v1.json) convey facts in project wording, with no copied official excerpt, logos or review records. This supports the **source side** of an attributed use; it is not an EU requirement to obtain a bespoke cloud authorization.

| Cloud record | Legal anchor and preserved limitation | Candidate use |
| --- | --- | --- |
| `fra-selected-visa-required` | [Regulation 2018/1806](https://eur-lex.europa.eu/eli/reg/2018/1806/2025-12-30/eng), Art. 3 and Annex I; selected citizenships, ordinary passport and European France only | Deterministic visa response, no API needed |
| `prt-selected-visa-required` | Same regulation; Portugal and the selected citizenships, subject to the recorded exceptions | Deterministic visa response, no API needed |
| `fra-eu-passport` | [Schengen Borders Code](https://eur-lex.europa.eu/eli/reg/2016/399), Art. 6(1)(a); issued within the specified ten-year window and generally valid three months beyond departure; emergency exception not decided | Controlled passport question |
| `prt-eu-passport` | Same article and ten-year/three-month conditions, scoped to Portugal | Controlled passport question |
| `fra-eu-stay` | Art. 6(1)–(2); shared rolling 90-in-180 limit, with specified residence/long-stay exclusions; no individual balance | Controlled short-stay question |
| `prt-eu-stay` | Same common limit and exclusions, not a new allowance for Portugal | Controlled short-stay question |

[Google APIs Terms §5(b)](https://developers.google.com/terms#b_submission_of_content) requires authority to grant Google the specified rights over submitted materials. [Gemini's unpaid terms](https://aistudio.google.com/docs/terms) permit product improvement and human review and prohibit submitting sensitive, confidential or personal information. Controlled input removes user-entered personal material from the outbound request by construction; it does not establish operator authority to grant Google's rights over the project wording, or confirm adult audience, eligible use and regions, and free project quota. Record digest pinning can prove identity, not that authority. The [approval registry](../rag/grounded.py) stays empty; all 13 cloud rights flags remain false. No special permission is needed merely to cite the laws or keep the existing deterministic results.

### Exact outbound boundary

For Gemini with the cloud corpus, generation can proceed only if **every** selected record has the external-processing flag and matching canonical SHA-256 **and** the entire request matches a server-owned preset. No coercion of a changed profile, filtering out inconvenient evidence, or fallback to academic data occurs. Nonmatching requests cannot reach token counting, generation or repair. Deterministic visa guidance completes before these external checks and does not use the provider.

- **Question/language:** only the canonical EN/RU phrases below, not the string submitted by the visitor.
- **Profile:** server-reconstructed France or Portugal, synthetic USA citizenship, ordinary passport, tourism, general-rules mode. Either no travel dates or the fixed synthetic interval 2026-12-20 to 2026-12-21; duration is unset and additional information is empty. There is no visitor identifier, lodging detail, visa route, stay history, or booking/review data. The server evaluation date is separate.
- **Evidence:** generated citation ID, record ID, publisher, title, official URL and locator, attribution basis, explicit project-summary label, summary and reviewed scope including conditions/exceptions. No raw regulatory excerpt. The token-count API receives the system text and controlled user JSON; schema bytes and framing are reserved locally. Generation also receives the schema with permitted complete summary sentences and citation IDs, and the existing single repair uses the same pinned evidence and numeric guards. The application still validates returned citations and renders official links independently of Gemini.

| Language | Passport | Stay |
| --- | --- | --- |
| EN | What is the short-stay passport validity rule? | What is the Schengen short-stay limit? |
| RU | Каков срок действия паспорта для краткой поездки? | Каков предел краткого пребывания в Шенгенской зоне? |

These presets are enforced on the existing forms, not a new deployment mode controlled by a browser flag. For a future smoke use Travel with no dates, or Combined with the fixed example interval if still valid for booking; otherwise use Travel and review the dated fixture separately. The visa rows need not be transmitted just because they were reviewed. If the existing top-ranked evidence also includes an unapproved record, expect abstention; do not weaken the gate to make a demo pass.

## NLP: one material question

The [prior structural inspection](phase12_6b1_blocker_resolution.md) of the exact sentiment joblib (SHA-256 `04689a8b4ba30f40a6c0239eba0ba71d543878efce93c20bd66b697356fda586`) found no raw review array, training records, or document list. It found a vocabulary of 15,587 unigrams and 73,439 bigrams, preprocessing, TF-IDF weights, logistic coefficients and a threshold. The learned weight arrays are not review texts; the vocabulary does retain literal source terms or pairs. This does not establish that the binary reproduces protectable expression or a substantial part of a protected database, nor does it prove that it does not. A label/score returned to an invited visitor is not a distribution of the reviews or joblib; placing the binary at the operator still creates a server copy.

The [exact Zenodo provenance](phase12_6f3_model_provenance.md) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en) support noncommercial use within the licensor's rights; there is no special cloud-hosting prohibition in the license. Developer confirmations support hosting their contributions, not downstream rights in third-party reviews or terms attached to the source collection. **Insufficient evidence to clear upload now**, not a finding of infringement or a requirement to seek a bespoke hosting permission when an adequate existing basis applies.

Ask the university or relevant rights holder this one question:

> For the original sentiment joblib pinned above, trained on Zenodo 1219899 v1, is a server copy for an invite-only, noncommercial university demonstration returning only sentiment labels and scores permitted under the applicable source rights and collection terms, given that the binary retains unigram/bigram vocabulary but no raw review records? Please identify the legal or permission basis that covers this use.

## Exact remaining actions

1. Obtain and retain the answer to the NLP question. If it supports hosting, build the full package using the verified manifest and [full Secrets template](../deploy/secrets.full.example.toml); do not replace or retrain the artifact.
2. Confirm the operator's authority over the exact project wording/payload and Google's free-tier conditions for the intended adult audience/host. If confirmed, record only the justified record-level approvals in a separately reviewed cloud corpus version, bind the final canonical record digests, update affected deterministic bindings and build/verify the matching E5 manifest. Start with passport/stay presets, not general free-text and not a blanket EUR-Lex approval. Keep the API key empty until separate authorization.
3. After approval, follow the [clean branch, Linux CPU and restricted deployment steps](phase12_7_cloud_release_package.md#exact-handoff-after-approval) in the existing repository. Use the full configuration, keep the release disabled until both gates are resolved, and authorize any future free-tier Gemini calls separately.

## Verification

**115 targeted tests passed** with the existing offline CPU E5 artifacts. A simulated approval for an in-memory Portugal passport record exercised the real adapter against a mock SDK: added free text or lodging data caused refusal before token counting; the exact preset reached mocked token counting and structured generation with the expected profile, attribution and citation. Production approvals stayed empty. The JavaScript lifecycle, both index checks, artifact-manifest integrity and `git diff --check` passed. The refreshed source-only snapshot is `.portfolio-phase12-7c-source` and excludes model files and restricted data.

No additional dependencies, real Gemini requests, uploaded artifacts, CI activation, commit, push or deployment.
