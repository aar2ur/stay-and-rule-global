# Phase 11D.2 — RAG Relevance Safeguard

## Root cause

For KGZ/GBR/ordinary/tourism, "Is visa required?" retrieved only the conditional Kyrgyz e-Visa passport-application record (dense score 0.871). It did not contain a citizenship-specific visa requirement or exemption. The existing safeguard recognized "visa-free" and selected Russian forms, but not ordinary English forms such as "Is visa required?" or "Do I need a visa?". Generation therefore received an application-procedure document for a nationality-level determination.

## Implementation

- Added narrow English/Russian visa-requirement intent recognition in [grounded.py](../rag/grounded.py).
- Explicitly excludes passport validity, e-Visa application, document, duration and visa-validity questions.
- For visa-requirement intent, selected context is filtered to evidence whose scoped text actually states a visa requirement or exemption. Topic labels and similarity alone are insufficient.
- Conditional e-Visa application records are not supplied as determination evidence and cannot establish visa-free entry.
- Existing profile, applicability, integrity, prompt-injection, citation, numeric and language guards remain unchanged.
- No corpus, retrieval ranking, model, generation configuration or historical evaluation artifact was changed.

## Tests

- Focused grounded tests: **87 passed**.
- Full Python suite: **388 passed**, 4 existing warnings.
- JavaScript lifecycle test: passed.
- pip check: passed.
- git diff check: passed.
- Corpus validator and frozen integrity tests: passed.

New focused coverage includes English/Russian paraphrases, procedural false positives, conditional e-Visa evidence, supported exemption evidence, missing/unsupported profiles and prompt injection. Existing Combined Assistant ML-fallback coverage remains passing.

## Post-hoc Phase 6 comparison

The original 24-question evaluation was rerun only as a **post-fix regression comparison**; historical Phase 6 files were preserved and restored byte-for-byte. Retrieval metrics were unchanged:

| Metric | Original | Post-fix |
|---|---:|---:|
| TF-IDF Recall@3 | 0.3636 (11) | 0.3636 (11) |
| Dense Recall@3 | 1.0000 (11) | 1.0000 (11) |
| Dense MRR@5 | 0.9545 (11) | 0.9545 (11) |
| Metadata filter violations | 0 | 0 |
| Automated status matches | 12/24 | 15/24 |

The status-match increase is not an accuracy claim. Remaining failures include existing Russian translation guards, malformed refusal structures, unexpected output scripts and clarification behavior. No independent held-out benchmark was created or tuned.

## Real verification

- LM Studio CLI smoke test for KGZ/GBR "Is visa required?": insufficient_evidence, reason nationality_visa_rule_missing, zero generation attempts and zero citations.
- Browser Travel & Regulations with the same KGZ/GBR question: localized abstention displayed.
- Browser supported KGZ/USA visa question: grounded answer with official Ministry of Justice citation C9ee71e4a.
- Browser passport-validity and e-Visa application questions: conditional e-Visa evidence shown with the official e-Visa citation.
- Browser Combined Assistant with KGZ/GBR visa question: ML accommodation estimate remained visible while RAG abstained.
- A browser run with LM Studio deliberately stopped was not performed; the existing automated service-error/ML-retention test remains passing.

## Limitations

The safeguard is a conservative phrase-and-evidence classifier, not a complete legal-language understanding system. It can abstain when a determination is not represented in the narrow frozen corpus. The generated answer remains informational and conditional; it does not establish legal eligibility or guarantee entry.

The existing Team Handover ZIP remains valid because no installation, dependency, model or reconstruction instruction changed.
