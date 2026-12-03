# Phase 11D — Final UX Polish and Regression Safety

## Scope

This change is limited to the Accommodation Estimate and Combined Assistant input and result presentation. The frozen XGBoost model, feature contract, country adjustment, NLP pipeline, RAG corpus/retrieval/generation configuration, dependency locks and evaluation evidence are unchanged.

## Implementation

- Added local-calendar Check-in and Check-out fields to both accommodation workflows.
- Check-out must be strictly later than Check-in. Nights are derived by counting dates from Check-in (inclusive) to Check-out (exclusive).
- Preserved the backend payload names `arrival_date`, `lead_time`, `stays_in_week_nights` and `stays_in_weekend_nights`; new fields are additive.
- Added automatic lead time and an optional validated override (0–709 days).
- Results now show nightly and total estimates, dates, nights, guests, hotel and meal details. Technical baseline/factor information is collapsed under a keyboard-accessible disclosure.
- Added responsive traveler metric cards and localized English/Russian labels, validation messages and number/currency formatting.

## Dataset weekday/weekend semantics

The Hotel Booking Demand documentation defines `StaysInWeekendNights` as Saturday or Sunday nights; therefore week nights are Monday–Friday. The implementation follows that definition and always satisfies `week_nights + weekend_nights == total_nights`. Nights exclude the Check-out date. Source: [Hotel Booking Demand paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/).

## Verification

- Baseline before this branch: 378 Python tests and the JavaScript lifecycle test.
- Final Python suite: **388 passed, 4 existing warnings**.
- JavaScript lifecycle regression: **1 passed**.
- `pip check`: no broken requirements.
- `git diff --check`: passed (only expected Git EOL advisory warnings).
- Corpus validator: 29 records, 22 sources, all five destinations, 34 reference answers; protected corpus and RAG index checks remain valid through the existing integrity tests.
- Real browser smoke test on port 8503: Accommodation, Review Sentiment, Travel & Regulations and Combined Assistant rendered and submitted. Combined Assistant returned an ML estimate plus grounded regulatory guidance with an official clickable citation. EN/RU switching preserved selected values and translated labels. Tested viewport widths 1440, 768 and 390 CSS pixels; measured document scroll width never exceeded client width.

## Backward compatibility

Legacy backend payloads remain accepted by `booking_dates`/`price_result`, and existing application tests pass. No model, corpus, retrieval, generation or dependency artifact was changed. The Team Handover ZIP remains valid because installation and reconstruction instructions are unaffected.

## Remaining limitations

- The price remains a historical educational Portuguese ADR estimate with a country price-level adjustment, not a live hotel quote or guaranteed internationally validated price.
- The RAG system remains a limited informational prototype with official-source coverage and applicability gaps; it is not legal advice.
- Browser verification was performed on the local application and LM Studio instance; it is not a substitute for production hosting or Client Day testing.
