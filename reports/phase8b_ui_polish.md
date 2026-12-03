# Phase 8B — UI polish and reliability check

Date: 2026-12-03
Branch: `feature/rag`

## Changes

- Added a client-side RU/EN switch for all four workflows. It updates tab labels, form labels, buttons, notices and disclaimers without submitting the component, so entered values remain in the DOM.
- Replaced free-form citizenship alpha-3 fields with searchable native country selectors. Submitted values remain ISO alpha-3 codes; the selector is convenience-only and does not imply verified RAG coverage for every citizenship.
- Added programmatic nightly and total accommodation estimates. Total uses the unrounded adjusted ADR multiplied by the submitted number of nights.
- Localized RAG statuses and rendered citations as `noopener` external links with source title and supporting excerpt text.
- Kept the combined workflow scope visible: ordinary passports and tourism only; unsupported profiles are clarified or declined.
- Kept the Phase 6B generation configuration, retrieval configuration and historical evaluation evidence unchanged.

## Russian Kyrgyzstan diagnostic

Request profile: KGZ, USA, ordinary passport, tourism; question in English: `Do I need a visa to visit Kyrgyzstan as a US citizen?`; Russian equivalent: `Нужна ли мне виза для поездки в Кыргызстан как гражданину США?`.

The English request returned `answered`, citation `C9ee71e4A`, dense retrieval, and a fitting 1,116-token prompt. The Russian request retrieved and passed applicability/context checks (1,127 prompt tokens) but the frozen Phase 6B validator rejected the generated response with `translation_numbers_changed`; no answer or citation was accepted. Therefore the failure is in generation-output safety validation, not retrieval or metadata filtering. The guard was not weakened and the frozen generation configuration was not changed. This remains a documented limitation.

## Browser evidence

The running Streamlit app was reloaded after the file change. Browser inspection confirmed four forms, ISO selectors (including USA), tab switching, RU label translation and preserved `lead_time=30`. The existing local LM Studio server remained available. Mobile and citation-link checks are recorded as pending if the Streamlit diagnostic overlay intercepts ordinary pointer clicks; no claim of semantic legal correctness is made.

## Verification

- Targeted application tests: 25 passed.
- `.venv/Scripts/python.exe -m pip check`: no broken requirements.
- `git diff --check`: no whitespace errors.
- Protected RAG/ML/NLP artifacts were not edited by this phase.

Known limitation: the repository virtual environment is intentionally not a globally complete environment; only the project `.venv` check is relevant. Russian numeric/translation guard failures remain abstentions by design.
