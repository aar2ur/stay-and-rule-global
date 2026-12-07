# Phase 12.14 — Restricted Gemini pilot

**Decision:** the stated private software-development portfolio and educational demonstration fits the documented developer-purpose restriction on the stated facts; revenue is not a requirement in the cited terms. The two Portugal records are suitable **source-side** candidates for that narrow pilot. **Do not create a production approval or enable the key yet.** The operator has described the use case but has not confirmed authority to grant Google's license over the exact project-authored payload or the actual age, regional access, and free project conditions below.

## Two records and their exact data boundary

| Record | Verified basis | Scope to retain |
| --- | --- | --- |
| `prt-eu-passport` | [Schengen Borders Code, Article 6(1)(a)](https://eur-lex.europa.eu/eli/reg/2016/399): issuance within the preceding ten years and generally at least three months of validity after intended departure. | Short tourism to Portugal, ordinary passport; retain the emergency exception to the remaining-validity requirement. This is not an individual passport determination. |
| `prt-eu-stay` | Same Code, Article 6(1)–(2): rolling 90 in 180, excluding qualifying residence-permit/long-stay periods. The [EU EES site](https://travel-europe.europa.eu/ees/rtl/what-is-the-ees.html) confirms Portugal participates in the shared calculation. | Limit the claim to the short-stay rule and its applicable common calculation; do not generalize to every country, infer a remaining balance or omit prior qualifying stays. |

Both [cloud records](../cloud_corpus/v1.json) independently describe legal facts. Their payload carries the project summary, scope and qualifiers, publisher (European Union), Schengen Borders Code title, EUR-Lex URL, locator, attribution basis and generated citation identifier. No official document snapshot, screenshot, logo or literal official excerpt is sent. The [EUR-Lex reuse notice](https://eur-lex.europa.eu/content/legal-notice/legal-notice.html?locale=en#copyright) supports this attributed factual reuse; EU-owned consolidated/editorial material is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode.en), with credit and indication of changes. The payload labels the summaries as project-authored. This is not permission to sublicense unrelated third-party material or submit raw sources. No additional bespoke EUR-Lex permission is indicated for these two attributed summaries of facts.

For both requests, the actual wire shape is the fixed project [system prompt](../rag/grounding_prompt.txt), language, one canonical pilot question, the server's as-of date, exactly the two evidence items described above, and a server-constructed profile: Portugal, synthetic USA citizenship, ordinary passport, tourism, general rules, no dates, no duration and empty additional information. Token counting receives the same prompt and controlled user JSON; generation also receives the bounded response schema with allowed source IDs/summary sentences. Existing bounded repair may add validator instructions, not new user data. No user reviews, hotel/booking data, free-text additions, real traveler identity, documents, credentials or confidential information are included in content sent for inference.

Checked on 2026-12-07 with existing local E5 and the existing index plus **in-memory-only** simulated approval. The mock captured both actual requests: EN selected passport then stay; RU selected stay then passport. No other evidence reached the mock. Canonical user-JSON fingerprints for this dated rehearsal were EN `6a82126e0f8f00f7833bda8ce9fd1649f6d4cddb02e97a1e839c6a7dace30634` and RU `eee08d4f3be30b75efc200313d592351655380da47dc77626afcec94ae164617`. These are audit fingerprints, not runtime approval digests or a claim about live provider behavior. The [Phase 12.13](phase12_13_gemini_activation.md) mocked positive EN/RU and negative regression results still apply. No generated index or archive was rebuilt in this phase.

## Exact authorization still missing

- **Content and terms:** The [Google APIs terms §5(b)](https://developers.google.com/terms#b_submission_of_content) require the submitting operator to hold the rights necessary for a worldwide, lasting, sublicensable grant to Google for the purposes specified there. The [unpaid Gemini terms](https://aistudio.google.com/docs/terms#data-use-unpaid) extend the applicable grant to prompts, system instructions and responses and allow product improvement and human review. They prohibit transmitting personal, sensitive or confidential material. The two source-side findings above do not establish rights over the project-authored prompt and wording. **The project rights holder or authorized representative** can confirm that authority and explicitly authorize submitting the exact controlled payload; if they do not control a contribution, obtain the confirmation from its holder. No separate user-input license is relied upon for these server-owned fixtures.
- **Operation:** **The deployment and Gemini project operator** must confirm this is a private 18+ developer demo in practice, with real access restricted to eligible locations and an eligible host connection, and that the project has remaining free quota with billing off. [Kyrgyzstan is supported](https://aistudio.google.com/docs/available-regions) and [Flash-Lite Standard has a free tier](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite), but neither proves those operational facts. No paid use or access from locations where these terms require Paid Services (EEA, Switzerland, UK). For the shortest pilot, admit only the authorized adult tester(s) operating from Kyrgyzstan; the apparent USA nationality in the form is synthetic and is not used to establish location.

**One practical confirmation for the authorized operator:** “I have authority over the project prompt, presets and the two identified summaries and authorize sending only the reviewed synthetic payload to unpaid Gemini on the stated terms; the demo is access-restricted to eligible adults in Kyrgyzstan, the host can access the free API, and billing is off with free quota available.” Record who provided it and when. If any clause cannot be confirmed, keep generation off; do not seek a generic commercial license or enable billing.

## Minimal update after approval

1. Record the confirmation and recheck the evidence window (expires 2027-01-05). Create the actual sidecar at `cloud_corpus/external_review_v1.json` with base digest `4c931fe6bf345410468e4a1568af8a56ce436a224c943ce587c75cd2f0638d74` and `record_ids` exactly `["prt-eu-passport","prt-eu-stay"]`. The proposed canonical-record pins **after** setting those two rights flags are below. Recompute before use; do not carry them over if the underlying review changes.

   | ID | Candidate post-review record SHA-256; not a production approval |
   | --- | --- |
   | `prt-eu-passport` | `c507fb6d937734115f1b50ca9fd3bf875c2a2ce33eee49f539508f8d68e84d97` |
   | `prt-eu-stay` | `d28639f3562a8f58e6b327565608ea4ee2e18bfa6c6f2cd11fc70c908eb9813f` |

   Add those exact pairs only to the independent digest registry after approval. Do not approve either visa rule or any French/general record. This report is the prepared candidate handoff; the runtime sidecar and production registry remain untouched.
2. Follow the [Phase 12.13 staged build and release commands](phase12_13_gemini_activation.md#exact-activation-order--only-after-approval). The current asset **841275910** remains usable for deterministic mode and rollback. Once the reviewed sidecar is installed, the old index rejects it by design; rebuild only the pinned cloud index in separate staging, update the three file checksums and publish a **new** matching private asset after authorization. Reuse both original joblibs and all existing E5 files byte-for-byte. Do not touch the current ZIP, academic files or `main`.
3. In the restricted full release, keep the existing cloud provider/model and quota guards. First validate the matched source/asset with `GEMINI_API_KEY=""`. After explicit live-test approval, enter the free project's key only in Streamlit Secrets and reboot. Stop on permission, quota, billing prompts or a failed ground-truth check. Roll back by blanking the key and rebooting; revert the reviewed source and asset together if necessary.

## Proposed live smoke (not executed)

In **Travel & Regulations**, choose Portugal, synthetic USA citizenship, ordinary passport, tourism; leave dates blank. Use no real traveler data.

| Language | Exact question | Expected |
| --- | --- | --- |
| EN | What is the short-stay passport validity rule? | Official citation and conditional ten-year issuance/three-month validity rule; not a visa decision |
| RU | Каков предел краткого пребывания в Шенгенской зоне? | Official citation, coherent Russian wording and 90/180; no guarantee or personalized allowance |

Run the blocked control first: append a phrase to either preset or ask about a non-approved destination. Expect no token-count or generation call. Verify the normal Kyrgyzstan-to-France visa control remains deterministic. For the two approved positive cases, check generated-answer status, positive attempt count, the relevant citation and legal qualifiers. One click can consume token counting, generation and a bounded repair, so stop after these planned requests.

No billing change, runtime sidecar, API call, command that retrieves a key, commit, push, new artifact or deployment.
