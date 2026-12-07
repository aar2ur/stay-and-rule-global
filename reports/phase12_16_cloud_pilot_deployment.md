# Phase 12.16 — Restricted Gemini pilot deployment handoff

## Release and validation

- The private deployment remains on `release/portfolio`. The clean, local release candidate is `23db02e55128b583ceafe918091cd8db26afead8`, a fast-forward from `c4737898b921bf5ef051faacf63ea88df3a8284f`. The candidate has 53 tracked files: the [runtime allowlist](../deploy/release_files.txt) plus the four existing Linux workflow and smoke-test files. No binaries, generated indexes, academic corpus, credentials, or new workflows were added to the release branch. Do not push it before the asset and its Secrets are ready: the updated entrypoint requires the overlay at startup.
- The [approval sidecar](../cloud_corpus/external_review_v1.json) and [independent digest registry](../rag/grounded.py) allow only `prt-eu-passport` and `prt-eu-stay`. The server reconstructs controlled synthetic requests; all other questions and evidence remain denied for external processing. Citation, numeric, temporal, abstention and quota controls are retained. Deterministic visa guidance remains independent of Gemini.
- Windows, Python 3.12: **558 passed, 1 skipped** in 44.64 s. The skip is the optional local Qwen tokenizer test; the four warnings are expected extreme-input ML extrapolation warnings. JavaScript request lifecycle, `pip check`, and Git whitespace checks passed. The prior [Phase 12.15 validation](phase12_15_gemini_pilot_activation.md) exercised all four workflows, and both pilot questions with offline E5 and mocked Gemini. No new Linux CI, real Gemini calls, or changes to the running app were made in Phase 12.16.
- Both original joblibs, base cloud index and E5 files match the [base artifact manifest](../deploy/artifact_manifest.json). The academic and pilot indexes passed local verification. The pilot selected all 13 cloud records for local retrieval, but only the two approved records are eligible for external processing.

## Upload only the small ZIP

| Asset | Bytes | SHA-256 | Action |
| --- | ---: | --- | --- |
| `portfolio-phase12-10-full.zip` (ID **841275910**) | 498,164,643 | `d24409de1e89d16603379d8d8457ea1ee6a011f2f1961731a5dabcc179b6dd08` | Leave in place; not rebuilt or replaced. |
| [portfolio-phase12-15-pilot-index.zip](../.portfolio-phase12-16-upload/portfolio-phase12-15-pilot-index.zip) (local, ignored by Git) | **91,313** | `81b0a370e2a302676d28f13aa412f55c97092930fe2127ad6883d68850b86b62` | Upload as a new asset next to the existing one. |

The small ZIP passed whole-file SHA-256, ZIP CRC, exact membership, safe extraction and per-file hashes. Its only three members are the manifest, SQLite evidence and NumPy vectors listed in the [pilot index manifest](../deploy/pilot_index_manifest.json).

1. Confirm private access, free-tier eligibility and available quota with billing off as recorded in the [approved pilot review](phase12_14_gemini_pilot.md). The evidence review window ends **2027-01-05**; do not activate after that without re-review.
2. Open the existing private [portfolio-assets-v1 Release](https://github.com/aar2ur/stay-and-rule-global/releases/tag/portfolio-assets-v1), select **Edit**, attach only the small ZIP under **Assets**, and save. Keep the existing files and tag. If the Release is not editable, stop rather than replacing or retagging it. [GitHub: editing a release](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository#editing-a-release).
3. From a terminal already authenticated to the private repository, run this metadata-only command. Copy the numeric `id` for the named ZIP, not the release ID or a download link. Verify the name and byte count, and compare the `sha256:` digest if GitHub supplies it. [GitHub release asset API](https://docs.github.com/en/rest/releases/assets).

   ```powershell
   gh api repos/aar2ur/stay-and-rule-global/releases/tags/portfolio-assets-v1 --jq '.assets[] | select(.name == "portfolio-phase12-15-pilot-index.zip") | {id,name,size,digest}'
   ```

## Streamlit: two additions, then a separate key update

1. While the current release is running, add only these top-level entries to [Streamlit app Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management). Keep the current base asset ID, checksum, read token, enabled workflow flags, cloud provider, model and quota settings. Ensure the Gemini key is blank during the initial smoke test; no live credential is needed yet.

   ```toml
   PORTFOLIO_PILOT_ASSET_ID = "<numeric-id-of-the-new-ZIP>"
   PORTFOLIO_PILOT_BUNDLE_SHA256 = "81b0a370e2a302676d28f13aa412f55c97092930fe2127ad6883d68850b86b62"
   ```

2. Once these Secrets are saved and the uploaded asset is verified, publish the prepared branch from this checkout. Do not push any tags. Wait for Streamlit to pick up the new commit; reboot the app if needed. Keep the same private audience, branch, entrypoint and Python version.

   ```powershell
   git rev-parse release/portfolio
   git push origin refs/heads/release/portfolio:refs/heads/release/portfolio
   ```

   The first command should show `23db02e55128b583ceafe918091cd8db26afead8`. Stop if it differs. With the key still blank, check Hotel Price Prediction, multi-review Sentiment, deterministic Travel, and Combined (including a successful ML result when RAG abstains). A provisioning failure must show a generic asset error, never credentials or signed links. Do not proceed if any workflow breaks.
3. For the two manual live tests only, set the existing Secrets entry `GEMINI_API_KEY = "<key-from-the-approved-unpaid-project>"` in Streamlit, not in Git or a terminal, and reboot. Do not change the model from `gemini-3.5-flash-lite` or enable billing. Stop on quota, permission, pricing or unexpected output; do not retry automatically.

## Manual live test inputs and acceptance

For both tests use **Travel & Regulations → Portugal → United States (USA) → ordinary passport → tourism**. Use the indicated UI language, leave dates, duration and optional fields empty, and enter the question exactly. This is a synthetic profile; do not include personal, booking or review data.

| Language | Exact question | Pass criteria |
| --- | --- | --- |
| EN | What is the short-stay passport validity rule? | English grounded answer states the usual issuance-within-10-years and validity-for-3-months-after-intended-departure rules for the covered profile, preserves applicable qualifications, and links to the official EUR-Lex citation. |
| RU | Каков предел краткого пребывания в Шенгенской зоне? | Русский ответ объясняет предел 90 дней в любом 180-дневном периоде, даёт ссылку на EUR-Lex и не утверждает, что разрешённый срок рассчитан лично для пользователя. |

Both results should be generated conditional guidance, not a deterministic visa answer or an abstention. If sanitized diagnostic status is already available, confirm `answered` / `supported_conditional_general_information` and at least one generation attempt for each question. Each submission can include token counting and bounded repair. For negative controls, use a harmless non-preset question (must abstain without calling Gemini) and Kyrgyzstan citizenship → France, ordinary passport, tourism, visa requirement (must still use deterministic guidance without calling Gemini). Keep the app private even after both tests pass.

## Rollback

- **Disable Gemini generation:** clear `GEMINI_API_KEY` in Streamlit Secrets and reboot. Leave the two pilot asset settings in place while the pilot source is deployed; the index is still required for startup.
- **Restore the prior runtime if necessary:** from the repository root, after confirming the release worktree is clean and at the pilot commit, run the commands below. Wait for the prior runtime to start, then remove only the two `PORTFOLIO_PILOT_*` entries and reboot if needed. Do not change the base asset or force-push.

  ```powershell
  git -C .portfolio-release-worktree revert --no-edit 23db02e55128b583ceafe918091cd8db26afead8
  git push origin refs/heads/release/portfolio:refs/heads/release/portfolio
  ```

**Handoff:** the owner must upload the small ZIP, retrieve its new ID, configure the private app and conduct the two live tests. The release branch is left local until those prerequisites are ready.
