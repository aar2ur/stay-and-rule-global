# Phase 12.15 — Restricted Gemini pilot release candidate

The operator confirmed the [Phase 12.14 requirements](phase12_14_gemini_pilot.md), including authority to submit the reviewed project payload and the restricted free-tier deployment conditions. This phase prepares activation locally. **It does not enable live Gemini or change the running Streamlit deployment.**

## Exact approval scope and artifact

The review sidecar marks **only** `prt-eu-passport` and `prt-eu-stay` as externally processable. The independent registry pins their approved canonical SHA-256 values, respectively `c507fb6d937734115f1b50ca9fd3bf875c2a2ce33eee49f539508f8d68e84d97` and `d28639f3562a8f58e6b327565608ea4ee2e18bfa6c6f2cd11fc70c908eb9813f`. No other records were approved. Every selected record must pass both gates, and the server still reconstructs only its own synthetic preset. Citation attribution, numeric and applicability checks, provider quotas and deterministic visa guidance are unchanged.

| Artifact | Deployment action |
| --- | --- |
| Existing full archive, private asset **841275910**, SHA-256 `d24409de1e89d16603379d8d8457ea1ee6a011f2f1961731a5dabcc179b6dd08` | **Reuse.** Contains both original joblibs, existing E5 and original cloud index, all unchanged. |
| Local `.portfolio-phase12-15-pilot-index.zip` | **Upload only after approval.** Size **91,313 bytes** (89.17 KiB); SHA-256 **`81b0a370e2a302676d28f13aa412f55c97092930fe2127ad6883d68850b86b62`**. |

The ZIP contains only three pinned files at `data/processed/rag_index_cloud_pilot_v1/`: `manifest.json`, `evidence.sqlite3` and `vectors.npy`. Existing E5 revision `614241f622f53c4eeff9890bdc4f31cfecc418b3` was used offline. All 13 records remain available locally; the vector hash is identical to the original. Index metadata and citation IDs reflect the two permissions. The [index-only manifest](../deploy/pilot_index_manifest.json) is disjoint from the full manifest. Secure provisioning runs the same exact-member, whole-ZIP and per-file checks independently for the two archives. The pilot profile only selects the pilot index when the review sidecar is present; a missing or corrupt pilot index cannot cause a silent fallback to the old index. **The full 475 MiB ZIP was not rebuilt.**

**Local verification:** 102 targeted tests passed. On the production approval/registry configuration, both Portugal cases passed with real offline E5 and a mocked Gemini SDK. The complete Windows smoke exercised all four workflows with the original joblibs and an empty key. The mini ZIP passed safe local extraction and per-file verification; both active pilot and academic indices verified, and the original base manifest and full ZIP SHA-256 still match. JavaScript lifecycle and `git diff --check` passed. There was no new Linux workflow, remote provisioning attempt or real Gemini call.

## Exact release sequence — after final deployment approval

1. Confirm the pilot is still within the evidence review window (through 2027-01-05; re-review if expired), operator access remains restricted as recorded, free quota is available and billing is off. Recompute the mini ZIP SHA-256. Attach **only** this mini ZIP to a private Release in the existing repository with a non-CI tag (e.g. `portfolio-gemini-pilot-assets-v1`). Do not reuse any validation tag. Read the ZIP's numeric asset ID (not the release ID). See [existing asset publication and least-privilege instructions](phase12_10_model_provisioning.md#private-github-release--only-after-permission-and-upload-approval).
2. Before updating the deployed branch, add the two new values to Streamlit Secrets; the old runtime ignores them. Keep the existing read token and base asset settings unchanged. Keep deployment on branch `release/portfolio`, entry point `deploy/streamlit_app.py`, Python 3.12. Do not paste a secret in source, terminal or chat:

   ```toml
   PORTFOLIO_ENABLED = true
   PORTFOLIO_ENABLE_SENTIMENT = true
   PORTFOLIO_GITHUB_ASSET_ID = "841275910"
   PORTFOLIO_BUNDLE_SHA256 = "d24409de1e89d16603379d8d8457ea1ee6a011f2f1961731a5dabcc179b6dd08"
   PORTFOLIO_PILOT_ASSET_ID = "<new-numeric-index-asset-id>"
   PORTFOLIO_PILOT_BUNDLE_SHA256 = "81b0a370e2a302676d28f13aa412f55c97092930fe2127ad6883d68850b86b62"
   RAG_PROVIDER = "gemini"
   RAG_CORPUS_PROFILE = "cloud"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   GEMINI_API_KEY = ""
   GEMINI_MAX_CONCURRENT = 1
   ```

   Preserve the existing `PORTFOLIO_GITHUB_REPOSITORY`, `PORTFOLIO_GITHUB_READ_TOKEN` and quota settings; the snippet isn't a replacement for the entire Secrets file.
3. Publish only the reviewed runtime changes to the deployed release branch. From the main project directory after approval, with a clean `release/portfolio` worktree and a synchronized remote:

   ```powershell
   $release = '.portfolio-release-worktree'
   $paths = @(
     '.gitattributes', 'cloud_corpus/external_review_v1.json',
     'deploy/pilot_index_manifest.json', 'deploy/provision.py',
     'deploy/streamlit_app.py', 'deploy/secrets.full.example.toml',
     'rag/cloud_corpus.py', 'rag/index.py', 'rag/grounded.py'
   )
   git -C $release status --short --branch
   foreach ($name in $paths) { Copy-Item -LiteralPath $name -Destination (Join-Path $release $name) }
   git -C $release add -- @paths
   git -C $release diff --cached --check
   git -C $release diff --cached --name-only
   ```

   Review those exact source paths, then commit and fast-forward `refs/heads/release/portfolio` only. Do not add generated indexes, archives, CI workflows or credentials to Git. Reboot Streamlit with an empty Gemini key; check price, multi-review sentiment, deterministic Travel and Combined. In the same access-restricted environment verify an unsupported question abstains and that France/Kyrgyzstan visa guidance still requires zero provider calls.
4. Only once the keyless checks pass and live testing is authorized, enter the free project's key via Streamlit Secrets and reboot. Run the one EN and one RU case below. Stop on quota, permission, unexpected output or pricing prompts; never enable billing. If needed, blank the key and reboot to switch off Gemini immediately. For full rollback, restore the prior source snapshot and retain base asset **841275910**; the old snapshot ignores the pilot asset settings.

## Two live tests, not executed

Both: **Travel & Regulations → Portugal → United States (USA), ordinary passport, tourism**, leave dates and optional details blank. This profile is synthetic and is not a claim about the operator's actual location.

| Language | Exact question | Expected |
| --- | --- | --- |
| EN | What is the short-stay passport validity rule? | Validated generative answer, 10-year issuance / 3-month validity, conditional wording and official citation. |
| RU | Каков предел краткого пребывания в Шенгенской зоне? | Validated Russian generative answer, 90/180 with official citation, no individual allowance claim. |

Confirm the result is a generated answer (`supported_conditional_general_information`, positive generation attempt count where backend diagnostics are available), not deterministic visa guidance or abstention. One question may use token counting, generation and a bounded repair. Do not send personal/booking/review data or ask an extra free-form question. No real API calls, push, new Release upload, billing activation or changes to the running deployment in this phase.
