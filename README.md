# Stay & Rule Global — Portfolio

A private educational Streamlit application for Portugal, Kyrgyzstan, Türkiye, France and Thailand. The interface supports English and Russian.

## What the app does

| Workflow | Output |
| --- | --- |
| Accommodation estimate | A frozen XGBoost model estimates historical hotel ADR. A separate country price-level adjustment scales the Portuguese baseline. This is not a live quote. |
| Review sentiment | The original TF-IDF and Logistic Regression pipeline classifies 1–10 English hotel reviews individually. Aggregates exclude rejected reviews and are not an official hotel rating. |
| Travel & Regulations | Multilingual E5 retrieves reviewed facts for the selected destination, passport, purpose, and travel period. Answers cite official sources, show the evidence review date, and clarify or abstain when evidence is insufficient. |
| Combined Assistant | Returns the accommodation estimate and independent regulatory guidance. A regulatory refusal does not hide a successful estimate. |

The cloud knowledge base contains **19 reviewed annotations**. The latest six cover the distinction between a visa and entry in France; lodging evidence for a Portuguese visa application; Kyrgyz e-Visa passport documents; two scoped Turkish stay/document rules; and the revised Thai 30-day exemption for ordinary French and Portuguese passports. See the [supplemental annotations](cloud_corpus/coverage_v1.json) for sources and qualifications.

## Gemini and privacy

The app evaluates questions and dates locally. Eligible EN/RU paraphrases can invoke Gemini for the **two previously approved Portuguese topics** (passport validity and the Schengen short-stay limit). Only a fixed canonical question, a synthetic profile and approved evidence can be sent. Raw user questions, travel dates, duration, booking inputs and reviews are not sent. The interface distinguishes generated answers from deterministic, evidence-based guidance. Missing provider access, an unsupported external request, or a failed generation does not prevent locally supported guidance.

## Evaluation and limitations

| Offline measure | Previous release | Current |
| --- | ---: | ---: |
| Final: answered with a matching source ID | 4/11 | **8/11** |
| Held-out Phase 6B: answered with a matching source ID | 5/16 | **11/16** |

Denominators count answerable regulatory cases in the frozen evaluation sets. This measures answer coverage and citation alignment, not legal accuracy, live Gemini quality, or parity with the academic corpus. The final local regression passed **602 tests**, with one optional Qwen-tokenizer test skipped. Windows smoke tests passed all four workflows; live browser acceptance for this release is separate.

Evidence is limited to reviewed topics and profiles, principally ordinary passports and short tourism. The present evidence review window ends **2027-01-05**. When supported, a historical or future request outside it is marked as last-known information, not current applicability; otherwise the app abstains. It does not decide individual admission, calculate remaining visa-free days from incomplete travel history, or reconstruct missing legal rules. Confirm current requirements with the cited authority.

## Deployment

The existing verified base and pilot archives are reused. The [small supplemental E5 index](cloud_corpus/coverage_vectors_v1.json) is hash-pinned and ships with this source release; there is no new external asset or model download. See [attribution](deploy/ATTRIBUTION.md) for sources and dependencies. To revert this update, revert its commit on `release/portfolio`; no asset or Secrets change is required.
