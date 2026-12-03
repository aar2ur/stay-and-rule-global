# Phase 11E.1 — Workflow Consistency Hotfix

## Scope and baseline

Work was performed on `fix/final-workflow-consistency` from synchronized `main`.
The pre-change baseline was **403 passed, 4 existing warnings**. No corpus,
retrieval ranking, review dates, model weights, generation configuration or
dependencies were changed.

## Confirmed causes

1. **Temporal divergence.** `app._rag_request` read only `start_date`. The
   Combined form supplied `check_in_date`, so Combined silently performed an
   undated evidence check while standalone RAG applied the requested travel
   date. This explains why a KGZ/USA request answered without a date but became
   `insufficient_evidence` for 2027-01-02.
2. **Visa context leakage.** Visa-intent filtering occurred after the evidence
   payload had already been assembled. Passport/e-Visa records could therefore
   reach generation even when they were not evidence for a visa requirement.
3. **Sentiment alias.** The NLP backend returns the Russian label `Негативный`
   for the negative class. The English UI mapped `Отрицательный` but not this
   backend alias, so the Russian label leaked into English results.
4. **Pluralization.** The existing localized result text always used `nights`.

## Implemented narrow fixes

- Combined requests now use `check_in_date` as the RAG `start_date`; the
  existing temporal eligibility checks remain unchanged.
- Visa evidence is filtered before evidence/citation context construction.
  E-Visa application and passport-validity records cannot establish a visa
  requirement by themselves.
- A future-date evidence gap returns a localized explanation that the reviewed
  evidence does not cover that future date; it explicitly does not describe
  this as legal expiry.
- UI post-processing normalizes all three sentiment classes and both backend
  Russian aliases, preserves confidence, and fixes the singular `1 night`
  display without changing payloads or model output.
- Added focused Python and JavaScript regression assertions.

## Runtime verification

- KGZ/USA, Russian, no travel date: actual LM Studio answer was grounded with
  citation `C9ee71e4a`.
- KGZ/USA, Russian, `2027-01-02`: actual result was
  `insufficient_evidence`, zero generation attempts, with the localized
  future-date evidence-review explanation. This is the intended temporal guard.
- KGZ/FRA, English, “Is visa required?”: actual LM Studio answer used only the
  visa-exemption record `C9ee71e4a`; unrelated passport/e-Visa context was not
  supplied. This is supported by the official Annex 1 evidence, not a
  citizenship-specific hardcoded answer.
- Browser on the current branch rendered all four tabs. Real sentiment
  submission displayed `Negative` in English and, after switching language
  without resubmission, `Негативный` in Russian with confidence preserved.
  Combined form showed the localized date fields, citizenship selector and
  one-night summary. A live Combined submission was observed in Streamlit's
  loading state while LM Studio loaded; CLI smoke tests above provide the
  completed real-generation evidence.

## Tests and integrity

- Full Python suite: **405 passed, 4 warnings**.
- UI lifecycle test: passed.
- `pip check`: no broken requirements.
- `git diff --check`: passed.
- `python -m rag.corpus`: 29 records, 22 sources, all five destinations,
  answer-eligible counts PRT 5 / KGZ 5 / TUR 5 / FRA 5 / THA 4; 10 development
  and 24 final questions; 34 reference answers.
- Frozen ML/NLP/corpus/index configuration was not modified; existing integrity
  tests remain the verification mechanism.

## Russian limitations

Russian generation remains subject to the frozen numeric, negation, language
and grounding validators. A future-date request is intentionally abstained
before generation. The successful no-date Russian smoke test does not prove
semantic translation correctness for every question; the runtime itself
documents that limitation.

## Handover

The existing Team Handover ZIP remains valid: no dependencies, models, corpus,
index or installation instructions changed.
