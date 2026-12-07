# Phase 12.17 — Cloud request lifecycle fix

## What was reproduced

With the deployed behavior, a synthetic Portugal / USA / ordinary passport / tourism request with non-preset dates (2026-12-12 through 2026-12-13) returned `controlled_input_required`; the same English question with both dates cleared then **succeeded** against mocked Gemini. The dated refusal never touched the pending set, recent fingerprints, or HTTP budget. The browser fixture confirmed that the refusal re-enables submit and the next event has a new ID and two blank dates. Replaying the current ID in the Streamlit callback did not rerun the request or replace the result.

The reproduced defect needed one additional condition: the first undated request found the provider slot busy. The old implementation inserted its fingerprint into the recent-submission window in `finally`, even though token counting was refused before SDK invocation. A fresh undated event then returned `duplicate_request` with zero SDK calls for those two events. This regression failed before the fix and passes afterward. Other pre-attempt failures, such as local quota rejection or credential setup failure, had the same unconditional retention path.

**Production distinction:** the displayed duplicate text identifies the quota fingerprint rejection, not the browser-ID check. The initial dated rejection cannot create that fingerprint. The available production observations do not show what created the matching pending/recent entry: an intervening locally refused request, an already attempted request, or an in-flight request are possible. The historical AI Studio totals do not establish whether the affected request reached Gemini. The reproducible code defect is confirmed; the exact production event history remains unknown.

## Lifecycle and fix

1. [Component JS](../ui/app.js) snapshots current form fields and sends a fresh ID via the Streamlit submit trigger. The pending flag blocks immediate repeat clicks. On rerender, only the matching response ID releases the form; stale responses do not replace the result.
2. The [Streamlit callback](../app.py) ignores a replay of the current RAG/Combined request ID and sets a server-owned, session-scoped quota identity. An empty Travel date parses as unset.
3. [Grounding](../rag/grounded.py) validates scope, retrieves and verifies evidence, handles deterministic visa guidance without Gemini, and requires an exact controlled preset and the independent evidence digest approvals before constructing the outbound request.
4. [Quota](../rag/quota.py) holds an opaque HMAC fingerprint across count, generation and any existing bounded repair. The change retains the short post-request fingerprint **only after an SDK attempt was admitted**. Requests still in progress are protected from the moment the fingerprint is acquired. A timeout, provider rejection, or other outcome after admission still retains it. Request/token budgets, cooldown, concurrent slot limit, window length and transport retry policy are unchanged.
5. The [Gemini adapter](../rag/gemini.py) reserves quota before each SDK call. New INFO messages from `rag.grounded` contain only allowlisted reason codes (preset block, duplicate, local quota refusal, and similar outcomes). Those from `rag.gemini` contain only the SDK operation (`count_tokens` or `generate_content`), after quota admission and immediately before invocation. With INFO collection enabled, these distinguish local refusal from an SDK attempt; an SDK attempt alone is not proof of HTTP delivery. No question, profile, request/session ID, API key, payload, raw upstream error or signed URL is logged.

## Validation

- Before fix: exact two-submit case passed; the injected busy-slot variant failed with the reported duplicate text and no Gemini SDK call.
- After fix: targeted cloud corpus, Gemini quota and adapter suites: **75 passed**. The regression used the real offline E5/pilot index and mocked SDK for the approved English passport and Russian 90/180 cases. It verifies distinct inputs/IDs, rerun handling, no dated-request admission, recovery after local refusal, genuine duplicate rejection, exactly two mock count and two mock generation calls, citations and numeric claims. Existing in-flight duplicate and concurrency tests also passed.
- The Windows full-artifact smoke passed with both original models and offline E5: Price, 10-review Sentiment, deterministic Travel, and Combined; Combined also preserved the price when the regulatory request was blocked and the mocked transport was not called. This was a local handler/Streamlit AppTest run, not a live browser or Linux rerun.
- Full Windows Python regression: **559 passed, 1 skipped** in 89.78 s. The skip was the optional local Qwen tokenizer; four warnings were expected ML extrapolation warnings. JavaScript lifecycle, `pip check` and `git diff --check` passed. No real Gemini requests.

## Minimal release update — only after approval

The release base remains `23db02e`. No model, corpus, registry, index, UI source, dependency, workflow, Secrets change or Release upload is required. Keep base asset **841275910** and pilot asset **844055643**, existing checksums, private access and current quota settings. The development commit should include the three runtime files, the two regression files and this report. From the feature checkout, after approval, copy **only** the three runtime files to the existing clean release worktree:

```powershell
$release = '.portfolio-release-worktree'
$paths = @('rag/gemini.py', 'rag/grounded.py', 'rag/quota.py')
git -C $release status --short --branch
git -C $release rev-parse --short HEAD
# Continue only if the worktree is clean and the base is 23db02e.
foreach ($path in $paths) { Copy-Item -LiteralPath $path -Destination (Join-Path $release $path) }
git -C $release add -- @paths
git -C $release diff --cached --check
git -C $release diff --cached --name-only
# Confirm exactly the three runtime paths before committing and publishing.
git -C $release commit -m 'fix: retain Gemini deduplication only after SDK admission'
git push origin refs/heads/release/portfolio:refs/heads/release/portfolio
```

Let Streamlit pick up the new commit. Keep pilot access private. For the operator-only live smoke, use the synthetic Portugal / USA / ordinary passport / tourism profile throughout:

1. Enter `What is the short-stay passport validity rule?` with start/end 2026-12-12 and 2026-12-13: expect the preset refusal and no provider call. Clear both dates, leave optional details blank, and submit once: expect the grounded 10-year/3-month answer and official citation.
2. Switch to Russian, leave dates/details blank and submit `Каков предел краткого пребывания в Шенгенской зоне?` once: expect a cited Russian 90/180 answer, not a personalized allowance. Do not enable billing or repeatedly retry an error. If sanitized INFO logs are available, distinguish the outcome from the SDK attempt using the markers above.
3. If necessary, disable generation by blanking the existing Gemini key and rebooting; leave asset Secrets unchanged. To undo the code change, revert only the follow-up release commit and push that revert normally. Do not alter the artifact release or force-push.

Nothing was committed, pushed or deployed in this phase.
