# Dataset Card: Hotel Booking Demand

## Summary

Hotel Booking Demand contains 119,390 historical booking records from two Portuguese hotels: an Algarve resort hotel (H1, 40,060 records) and a Lisbon city hotel (H2, 79,330 records). The booking-arrival period is July 2015 through August 2017. The data was extracted from hotel property-management systems and de-identified.

## Source and download

- Primary publication: [Hotel booking demand datasets](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/), Data in Brief 22 (2019), DOI [10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126).
- Reproducible public CSV mirror: [TidyTuesday hotels.csv](https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv).
- License: the publication is open access under CC BY 4.0. The mirror is used as a download convenience; verify any redistribution terms before publishing the raw file.

## Features and target

The candidate target is `adr` (average daily rate). Available fields include hotel, cancellation status, lead time, arrival date components, stays, adults, children, babies, meal, country, market segment, distribution channel, repeated-guest status, previous bookings, deposit type, agent/company, room types, booking changes, parking requests, special requests, reservation status and reservation status date.

The initial model must use only information available at the prediction point. `adr` is the historical target and must not be confused with a current quote or guaranteed currency.

## Limitations and potential bias

- It represents only two Portuguese hotels and does not cover the five MVP countries.
- It is historical, hotel-specific and affected by local seasonality, policies and market mix.
- The source documents the state of several fields on the day before arrival. Fields such as final room assignment, reservation status, cancellation outcome and status date can leak post-booking information if used for an initial-price prediction.
- Missing values and coded fields such as `agent`, `company`, `country` and room types require explicit handling.
- Guest, channel and market-segment composition may not represent the wider hotel market.

## Intended use

Educational comparison of a baseline, Random Forest and XGBoost for historical ADR estimation, with a documented time-aware or grouped validation strategy. Not for live pricing, revenue management or individual profiling.

## Frozen model status and external validation

The selected final estimator is XGBoost configuration 05 with `random_state=42`. It was trained on 87,013 availability-eligible records from the historical Portuguese dataset and evaluated once on 17,735 untouched chronological test records. The accepted test metrics are MAE 32.8302, RMSE 42.8336 and R² 0.4345; these are historical in-distribution evaluation results, not international validation results.

Independent international hotel-price validation is deferred, not successfully completed. The feasibility study did not establish a sufficiently comparable and licensed dataset with complete booking conditions, taxes, currencies and realized ADRs for the five MVP countries. Contemporary advertised rates must not be presented as validation evidence for this historical model. See [the feasibility report](../independent_price_validation_feasibility.md).

The fitted export artifact is currently pending: the notebook contains the reproducible final-training code and saved metrics, but no fitted pipeline is available in the active kernel and no serialized model exists under `models/`. Export and inference integration must therefore wait for explicit restoration or recreation of the frozen fitted pipeline.
