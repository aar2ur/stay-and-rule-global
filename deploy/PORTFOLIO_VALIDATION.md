# Full portfolio release: native Linux validation

The private repository stays private. The full four-workflow release is the target. Do not run Actions or enable Streamlit before approval.

## Check the actual free allowance

As the billing owner, open GitHub **Profile → Settings → Billing & Licensing** (for an organization: **Your organizations → Settings → Billing & Licensing**). Open **Usage**, select the current billing period, filter to **Actions**, and check the owning account's included compute consumed and remaining. Do not filter to this repository when calculating the balance; other jobs share it. Compare with the [included-usage table](https://docs.github.com/en/billing/reference/product-usage-included) and [Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions). The allowance may be shown in currency rather than minutes.

In **Budgets and alerts**, confirm Actions paid overage is blocked. If applicable, use an Actions product budget of USD 0 with **Stop usage when budget limit is reached**, not an alert-only budget. Confirm it applies to the owning account. Run only if the available allowance covers the standard Ubuntu Linux rate for the full 15-minute timeout, with headroom for concurrent account usage, and no paid overage is possible. Do not change payment settings to proceed. See [GitHub budget instructions](https://docs.github.com/en/billing/how-tos/set-up-budgets).

## Activate the prepared run only after approval

From the existing repository, inspect the local orphan branch:

```powershell
git log -1 --oneline release/portfolio
git rev-list --count release/portfolio
git ls-tree -r --name-only release/portfolio
git ls-remote origin refs/heads/release/portfolio refs/tags/portfolio-linux-v1
```

The release tree should have one root commit, the reviewed [source allowlist](release_files.txt), the workflow and its smoke script. Confirm no academic documents, raw inputs, project binaries, indexes, notebooks or secrets. The remote branch/tag should be absent. After approval and the budget check, publish the source-only branch and then deliberately push the dedicated validation tag:

```powershell
git push origin refs/heads/release/portfolio:refs/heads/release/portfolio
git tag portfolio-linux-v1 release/portfolio
git push origin refs/tags/portfolio-linux-v1:refs/tags/portfolio-linux-v1
```

Do not force-push or retag a prior run. Under **Actions → Portfolio Linux CPU smoke**, confirm the run points to the reviewed release SHA. It checks CPU-only dependency resolution, pip check, disabled startup, four-tab markup, XGBoost DMatrix, synthetic ten-review aggregation, pinned public E5 and offline encoding/index load, deterministic cited visa, no Gemini transport and Combined partial success. The job uses one standard Ubuntu 24.04 runner and Python 3.12, no CI caches/asset uploads or provider credentials. Only public pinned E5 weights are fetched; no project joblibs are fetched, pushed or rebuilt. It does not establish cross-platform loading of the original joblibs or production memory fit.

## After a passing source-only run

Resolve the specific sentiment hosting question and the controlled Gemini approval/eligibility steps in the Phase 12.7C report. Attach the [E5 MIT notice](E5-MIT-LICENSE.txt) alongside any authorized private asset release. With separate approval, verify original binaries, the cloud index, cold startup and memory on native Linux. Select `deploy/streamlit_app.py`, Python 3.12, branch `release/portfolio`, and the [full template](secrets.full.example.toml). Keep the release disabled and the Gemini key empty until the remaining gates are resolved. Do not launch the reduced fallback.
