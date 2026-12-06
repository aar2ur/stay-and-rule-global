# Phase 12.7 — Cloud release package

**Decision:** prepare an invitation-only university release with accommodation estimates, deterministic Travel & Regulations, and Combined. **Do not deploy yet.** No sentiment model or Gemini generation in the initial hosted release. Local academic operation and the original NLP workflow are preserved.

## Developer confirmations and attribution

Recorded from the owner’s Phase 12.7 message, not independently verified or signed:

- Arthur confirms that he trained the existing XGBoost model using Codex and the documented Hotel Booking Demand dataset, without substitution. He authorizes cloud hosting of his model to the extent of his rights. This supplies the missing author confirmation identified by the [provenance review](phase12_6f3_model_provenance.md); it is not a contemporaneous export log pairing the input and output hashes.
- Arthur reports that Sabyr agrees to hosting his NLP contribution and trained model. This is a second-hand report, not a direct statement from Sabyr or permission from the original review authors or database rights holders.

[Release attribution](../deploy/ATTRIBUTION.md) travels with the source snapshot. It names both model contributors, datasets, primary sources, mirror where relevant, license and changes made. Preserve original supplied notices for any material redistributed. The [Hotel Booking Demand publication](https://doi.org/10.1016/j.dib.2018.11.126) and its [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/legalcode.en), together with Arthur’s confirmation, support the private XGBoost path on the available evidence. This does not authorize distributing raw bookings or grant rights Arthur does not hold. The World Bank country adjustment is derived from ICP and separate from training.

**NLP: not supported for hosting on the present evidence, but not expressly prohibited by CC BY-NC.** The preserved [Zenodo record](./nlp_colab/zenodo_record.json) identifies release 1219899 v1 as CC BY-NC 4.0; live record access was unavailable during this verification. Under [CC BY-NC 4.0 §§1, 2, 3 and 4](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en), the relevant grant is limited to rights held by the licensor and uses not primarily directed toward commercial advantage or monetary compensation; attribution and database-rights conditions may apply. A closed, course-only, unmonetized demo can fit the NC purpose in principle. A portfolio used to solicit paid work should not be assumed to fit simply because access is free. Serving labels instead of reviews is not dataset redistribution, but server-side hosting makes a copy of the model, which retains a vocabulary of n-grams. The surviving gap is whether the upstream collection and later reuse of the reviews were authorized or otherwise supported, and whether the trained binary retains third-party protected material or applicable contractual obligations. Do not treat those uncertainties as evidence of infringement or clearance. To enable later, obtain documented upstream permission for the exact corpus/use or a reasoned university determination that the specific hosting and binary do not require it. Sabyr’s agreement cannot supply that basis.

## Local packages and boundaries

- [Source allowlist](../deploy/release_files.txt): 44 files in an isolated local snapshot. Includes only the runtime, cloud corpus, dependencies, attribution, production data table and necessary UI assets. No restricted academic corpus, raw data, notebooks, review records, academic index, local caches, credentials, Qwen weights, or CI workflows. The existing repository branches still contain academic history; a clean source-only release branch is needed.
- [Asset builder](../deploy/prepare_release.py): generated a separate, Git-ignored local ZIP containing 15 files: verified XGBoost joblib, cloud E5 index, and pinned safetensors encoder plus its runtime files and model card. No sentiment binary. Measured **493,740,255 bytes**; local SHA-256 **`57c2209ff0c6d159ae0d07df1bd5d314813d768b4a9bc6d2a83f17941cf5a602`**. Check the hash of the exact archive uploaded; rebuilding may change ZIP metadata. The [pinned E5 model page](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) labels the release MIT. Retain its model card and supply the applicable upstream copyright and MIT permission notice with any eventual distribution; the prepared archive includes the model card, not a separately verified full MIT notice.
- [Provisioning](../deploy/provision.py) verifies ZIP SHA-256, exact ZIP membership, sizes and per-file digests before installation/deserialization. Do not replace pins from untrusted sources. A full archive that also contains sentiment is rejected by the no-NLP member list. Use a repository-scoped, read-only fine-grained token stored only in server Secrets; [GitHub's asset API](https://docs.github.com/en/rest/releases/assets#get-a-release-asset) specifies Contents: read. The token is not forwarded to redirected asset URLs.
- [Entry point](../deploy/streamlit_app.py) is still disabled unless explicitly enabled. `PORTFOLIO_ENABLE_SENTIMENT=false` omits the asset, removes the review tab/form, and rejects forged review submissions server-side. The local app defaults to retaining sentiment. Keep `GEMINI_API_KEY=""`; the provider adapter is configured for keyless deterministic guidance, not external inference. The external-processing registry remains empty.

## Validation

- Windows/Python 3.12: 73 targeted regressions passed, including absence/corruption, disabled startup, selective provisioning and server-side review guard. JavaScript lifecycle and `pip check` passed; both index and original model digests checked against their manifests. Linux compatibility of the selected wheel is static only: the dependency file targets CPython 3.12, x86-64 manylinux glibc 2.28+, CPU PyTorch and XGBoost CPU; native resolution and full-process memory are not established.
- Clean-package smoke: extracted the exact ZIP with the production verifier into a temporary copy of the isolated source snapshot. Without academic files or a sentiment joblib, Streamlit AppTest verified disabled and explicitly enabled local startup. The real local XGBoost and E5 then returned the accommodation estimate, France visa-required guidance and the Combined result. Exactly three tabs were present. The Gemini transport mock recorded zero calls. This was not a deployed browser run.
- [Inactive CI draft](../deploy/portfolio-linux.yml.example): Ubuntu 24.04, Python 3.12, 15-minute timeout, no paid runners, dependency/cache/artifact uploads or Gemini access. A deliberately pushed validation tag on the clean branch triggers the draft if installed after approval. The tag avoids changing the default branch, where GitHub requires [a workflow file for workflow_dispatch](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_dispatch). It validates only clean source, CPU dependencies and disabled startup. Cross-platform loading of joblib and the E5/index bundle remains pending.

## Exact handoff after approval

1. Keep the existing repository private. Produce an orphan worktree **of the same repository** (not a new repository) so even the parent history of the release commit is clean. From the project root, use the configured Python 3.12 interpreter:

   ```powershell
   git worktree add --orphan -b portfolio-release ..\stay-rule-portfolio-release
   $releaseRoot = (Resolve-Path ..\stay-rule-portfolio-release).Path
   $releasePaths = Get-Content deploy/release_files.txt
   foreach ($name in $releasePaths) {
       $target = Join-Path $releaseRoot $name
       New-Item -ItemType Directory -Force (Split-Path $target) | Out-Null
       Copy-Item -LiteralPath (Join-Path .portfolio-phase12-7-source $name) -Destination $target
   }
   git -C $releaseRoot add -- @releasePaths
   git -C $releaseRoot diff --cached --check
   git -C $releaseRoot diff --cached --name-only
   ```

   Verify that the list equals the allowlist and that the corpus digest matches; commit and push just `portfolio-release` after approval. Do not deploy from `feature/cloud-deployment` or `main`. Branch selection is not a repository access-control boundary: confirm any OAuth integration's access to other refs is acceptable before connecting the private repository.

2. Confirm remaining included Actions compute and no paid overage in the owner’s Billing and Budgets dashboard ([GitHub billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions)). With separate approval copy the draft to `.github/workflows/portfolio-linux.yml` **only in the clean worktree**, commit it there, and push that branch. Deliberately tag that verified commit `git -C $releaseRoot tag portfolio-linux-v1` and push **only** `refs/tags/portfolio-linux-v1`. Do not tag the academic commit. Wait for the source-only native run; no project model is required.

3. Once notices and asset delivery are approved, associate a separate private GitHub Release with a tag of the clean release branch (not the validation tag), and upload only the reviewed no-NLP ZIP. Copy its numerical asset ID and confirm the exact ZIP digest with `Get-FileHash -Algorithm SHA256 .portfolio-phase12-7-assets.zip`. Preserve the upstream E5 permission notice with the authorized distribution. Do not expose the Release or upload the sentiment artifact.

4. In [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), select the existing private repository, branch **portfolio-release**, entry point **deploy/streamlit_app.py**, Python **3.12**. Use [the placeholder template](../deploy/secrets.example.toml) with the reviewed ZIP digest, numeric asset ID, repository and read-only token. Initially leave `PORTFOLIO_ENABLED=false`, `PORTFOLIO_ENABLE_SENTIMENT=false`, `RAG_CORPUS_PROFILE="cloud"`, `RAG_PROVIDER="gemini"` and `GEMINI_API_KEY=""`. Confirm the app is private, verify a signed-out browser is denied, and do not invite viewers yet.

5. After asset-delivery approval, enable only the operator’s private smoke session by setting `PORTFOLIO_ENABLED=true`. On Linux, verify approved artifact load, cold startup without restarts or memory kill, price, France visa guidance, unsupported travel abstention and Combined partial success. Do not submit sensitive traveler data. Invite only intended users via [Streamlit private sharing](https://docs.streamlit.io/deploy/streamlit-community-cloud/share-your-app) after the smoke passes. If startup fails, disable the entry point again, reboot to clear cached state, and check dependency/asset delivery against the recorded release. Roll back the release branch only to a known-good clean snapshot; revoke any exposed or obsolete token. Do not make the app public or set a Gemini key as a workaround.

**Not performed:** no upload, native CI, dependency installation, live Gemini calls, commit, push or deployment.
