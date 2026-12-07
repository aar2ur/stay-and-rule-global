# Phase 12.13 — Gemini activation preparation

**Decision (2026-12-07): do not activate Gemini yet.** Geographic and model availability are documented; an eligible professional/business developer use for this particular hosted audience and authority to submit the complete payload have not been confirmed. The four existing workflows remain available, including deterministic visa guidance and Combined partial success. The owner reported successful online smoke tests; this phase did not repeat them or change the deployment.

## Free tier and data handling

- Google lists [Kyrgyzstan as an available region](https://aistudio.google.com/docs/available-regions) and [Gemini 3.5 Flash-Lite Standard](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite) with free input and output. This does not verify this project's remaining quota, serving region or eligibility. Application-grounded generation uses supplied evidence, not the Google Search grounding tool.
- The [Gemini Additional Terms](https://aistudio.google.com/docs/terms) specify professional or business developer use, not consumer use. A personal account or noncommercial purpose is not itself prohibited, but it is not enough to establish that a personal/consumer deployment qualifies. For an adult university developer portfolio, document the actual intended use and audience before acting; if it is consumer use or eligibility remains unclear, keep Gemini off. Verify host and actual user access locations, not the passport or destination entered in the form. An invite alone does not establish these conditions. The terms require Paid Services when making API clients available to users in the EEA, Switzerland or UK; this project must not activate billing or bypass the restriction.
- For unpaid processing, Google can use submitted content and responses for improvement, with human review, and prohibits submitting personal, confidential or sensitive information. [Google APIs Terms §5(b)](https://developers.google.com/terms#b_submission_of_content) requires authority to grant Google the relevant rights over the submitted content. Confirm authority over project wording and the complete synthetic payload separately from the official facts. The controlled request reconstructs the approved preset, not the visitor's free text or profile. It sends no real itinerary, booking estimate, review, or account/session identity; the system prompt, synthetic question/profile, review date and authorized evidence still go to both the token counter and generator as applicable.

## Six EUR-Lex records

The [EUR-Lex notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en#copyright) generally permits reuse of legal documents unless otherwise stated; EU-owned consolidations and editorial content are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en), with source credit and indication of changes. The cloud records use independently authored factual summaries, identify the official source and section, and omit underlying source excerpts. This supports attributed factual reuse, not unconditional provider authorization. Keep the publisher, URL, locator, project-summary label, numerical qualifiers and scope attached.

| Record | Source and necessary handling | Proposed external status |
| --- | --- | --- |
| `fra-selected-visa-required` | [Regulation 2018/1806](https://eur-lex.europa.eu/eli/reg/2018/1806/2025-12-30/eng), Article 3 and Annex I, limited citizenship/passport and European France scope | Local deterministic only; no reason to transmit |
| `prt-selected-visa-required` | Same regulation; retain Portugal and recorded exceptions | Local deterministic only |
| `fra-eu-passport` | [Schengen Borders Code](https://eur-lex.europa.eu/eli/reg/2016/399), Article 6(1)(a), ten-year issuance and three-month remaining validity, subject to exceptions | Eligible source-side candidate; not approved |
| `fra-eu-stay` | Schengen Borders Code, Article 6(1)–(2), 90 days in rolling 180, not an individual eligibility decision | Eligible source-side candidate; not approved |
| `prt-eu-passport` | Same Article 6(1)(a), limited to the Portugal tourism preset | First pilot candidate; not approved |
| `prt-eu-stay` | Same Article 6(1)–(2), shared Schengen cap, excludes applicable residence/long-stay periods | First pilot candidate; not approved |

Initially review **only the two Portugal records** for the controlled EN/RU pilot. The candidate France rows are not necessary to give the initial pilot coverage; another unapproved record may be selected for France. Do not silently remove unapproved results after retrieval or approve accommodation evidence to make a demo pass. All other records remain deny-by-default.

## Prepared code and compatibility

The [cloud loader](../rag/cloud_corpus.py) can read a separately reviewed sidecar, `cloud_corpus/external_review_v1.json`. No sidecar exists in the working tree. It accepts only distinct IDs from the four eligible pilot facts, and binds them to the SHA-256 of the exact base corpus. It neither alters the frozen snapshot nor marks visa rows eligible for processing. The [index loader](../rag/index.py) checks the sidecar digest when present. The independent canonical-record registry in [the RAG service](../rag/grounded.py) remains **empty**; both positive rights and matching exact record digests must pass on **every** item. Controlled inputs, query filtering, date and applicability gates, citation/schema/numeric checks, quota and safe abstention are unchanged. No key can enable generation without the two evidence gates.

**Current asset compatibility:** with no sidecar, the manifest keys and canonical record bytes remain the same. Keep the existing private asset **841275910** and current E5 index; no production rebuild or asset replacement is needed for this dormant change or its regression checks. Once actually approved, adding the sidecar changes canonical rights and index identity. The existing index must reject that combination rather than silently accept old evidence. A matched replacement of the **three cloud index files** and updated pins is required for this design's activation; original XGBoost, sentiment, E5 weights and academic files stay unchanged. The existing provisioner delivers an atomic full ZIP, so package the new index with the unchanged artifacts as a **new** asset rather than replace the current one. Preserve the old branch/asset pair for rollback.

## Exact activation order — only after approval

1. Confirm an eligible intended use and adult/allowed audience, the hosting access region, free-only project status and current quota in AI Studio. Do not resolve uncertainty by billing activation. Confirm authority to submit each exact project annotation and synthetic payload under Google's terms. Record the approver, date, scope, and basis for each record in the review record. Keep the application key empty until both policy and evidence gates are ready.
2. In a separately reviewed release change, create the sidecar with the base corpus digest and **only** the specifically authorized IDs. Example shape, not an approval:

   ```json
   {"corpus_sha256":"<verified-base-corpus-sha256>","record_ids":["<individually-approved-id>"]}
   ```

   Compute SHA-256 of `canonical(record).encode("utf-8")` from `load_records(profile="cloud")` **after** the sidecar has been applied. Add only the matching reviewed pairs to the external registry. Do not use a wildcard, an environment override or a list of URL domains. Include the reviewed sidecar explicitly in the clean release tree/allowlist; do not copy academic files.

   ```powershell
   python -c "import hashlib; from rag.index import canonical, load_records; print([(r['id'], hashlib.sha256(canonical(r).encode('utf-8')).hexdigest()) for r in load_records(profile='cloud') if r['rights']['external_processing']])"
   ```
3. With the pre-provisioned E5 and unchanged base snapshot, build and verify a **separate** staging index before changing any release asset:

   ```powershell
   $env:HF_HUB_OFFLINE = '1'
   $env:TRANSFORMERS_OFFLINE = '1'
   python -m rag.cli build --profile cloud --as-of 2026-12-06 --index .portfolio-gemini-pilot-index
   python -m rag.cli verify --profile cloud --index .portfolio-gemini-pilot-index
   ```

   Before activation, recheck the evidence review window (2026-12-06 through 2027-01-05); if stale, re-review the facts rather than backdating a production check. In isolated staging, put the three files at the existing cloud index paths, update their byte sizes/SHA-256 in the pinned artifact manifest, and verify the matched clean source and archive together. Use the existing `python -m deploy.prepare_release assets <new-local-zip> --include-sentiment` in the staged packaging tree. Run the same offline regression and provisioning checks. On separate authorization, publish the new private asset and exact matching release snapshot with the Gemini key still empty, following the [existing private release steps](phase12_10_model_provisioning.md#private-github-release--only-after-permission-and-upload-approval). Do not overwrite the current asset or run a tag-triggered workflow unintentionally.
4. In [Streamlit Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management), keep the full workflow settings and set the new private asset ID and verified ZIP digest. Preserve `PORTFOLIO_ENABLE_SENTIMENT=true`, `RAG_CORPUS_PROFILE="cloud"`, `RAG_PROVIDER="gemini"`, `GEMINI_MODEL="gemini-3.5-flash-lite"`, and `GEMINI_MAX_CONCURRENT=1`. Retain the remaining existing limits; lower them if the actual free quota requires it. Keep the GitHub read token server-side. Verify the pinned bundle and deterministic/ML/NLP behavior with `GEMINI_API_KEY=""` first.
5. Only after explicit live-test approval, set the free project's key solely in Streamlit Secrets. Reboot to clear cached settings and check access restrictions. Run negative controls first, then at most one EN/RU request each below, stopping on quota, permission, unexpected output or a paid-upgrade prompt. Token counting and a bounded repair also consume calls; never assume one click equals one provider call. Do not send any personal data. If rollback is necessary, blank the key and reboot immediately; if replacing the content, revert source and asset ID/digest together.

## Local test matrix and future smoke inputs

All generation cases use **Travel & Regulations → Portugal → United States (USA), ordinary passport, tourism**, dates blank and no lodging history or other qualifiers. The citizenship is a synthetic fixture, not the user's real citizenship or a geographical eligibility claim.

| Case | Exact question / input | Expected observation |
| --- | --- | --- |
| EN generative | `What is the short-stay passport validity rule?` | Successful validated generation, source citation and 10-year/3-month facts, general conditions visible; not a visa determination |
| RU generative | `Каков предел краткого пребывания в Шенгенской зоне?` | Validated Russian output, cited 90/180 facts, not a personalized remaining balance or visa determination |
| Unsupported prose | Append unapproved extra text to the EN preset | Refusal before counting/generation, even with mocked evidence approval; do not test with real personal data |
| Unsupported evidence | Ask Türkiye's passport validity question | Evidence not approved, no provider request |
| Deterministic control | France, KGZ, ordinary passport, tourism: `Is a visa required?` | Existing cited visa-required conclusion, zero provider calls |

For a future authenticated smoke, distinguish actual generation by the structured status/reason `answered` / `supported_conditional_general_information` and a positive generation attempt count; deterministic visa guidance has zero attempts and its own reason. A graceful refusal is not a successful generation test. Existing guards do not automatically prove the quality of every translation; manually compare qualifiers as well as numerics and links.

## Verification completed

- **556 Python tests passed; 1 skipped** (optional Qwen tokenizer not installed). The Portugal EN and RU cases used actual offline E5 retrieval and a temporary shadow index with simulated approvals and a mocked Gemini SDK. Both generated structured results, passed citation/numeric checks, and abstained before token counting when the second approval gate was absent. Unsupported and extra-input negative controls passed.
- The Windows full-artifact rehearsal passed all four application workflows using the original artifacts with offline E5 and a mock-only Gemini check. This was not a new online test. Both existing index verifiers, installed artifact checksum verification, JavaScript lifecycle, `pip check` and `git diff --check` passed. The existing local full ZIP still matches the deployed asset pin; no real release archive was rebuilt.
- No production permission sidecar, registry entries, secrets, billing changes, actual Gemini calls, commits, pushes or deployment changes.
