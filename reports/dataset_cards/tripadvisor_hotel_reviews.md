# Dataset Card: TripAdvisor Hotel Reviews

## Summary

This dataset contains 20,491 hotel reviews collected from TripAdvisor, with review text and a 1–5 rating. The BERD record identifies the authors as Md. H. Alam, Woo-Jong Ryu and SangKeun Lee and reports a 2020 version 2 record.

## Source and download

- Dataset page: [Kaggle TripAdvisor Hotel Reviews](https://www.kaggle.com/datasets/andrewmvd/trip-advisor-hotel-reviews).
- Provenance record: [BERD metadata record](https://berd-platform.de/records/cfnms-dv956).
- License: the primary Kaggle redistribution license was not independently visible in the official page during verification. Secondary dataset metadata mentions CC BY-NC 4.0, but that claim is not treated as verified. Obtain and retain the Kaggle metadata/license before redistribution or publication.

## Features and target

The documented fields are review text and a 1–5 rating. A sentiment target may be derived from the rating only after the label policy is approved; the original dataset is not a country-balanced hotel-review benchmark.

## Limitations and potential bias

- The reviews are user-generated and may contain selection, language, platform and moderation bias.
- The country and hotel coverage needed for the five MVP destinations is not established by the verified metadata.
- Ratings are ordinal user judgments, not objective hotel quality measurements.
- Duplicates, empty text, language variation, sarcasm and class imbalance must be checked during a future EDA stage.
- A sentiment model trained here should not be presented as verified evidence about a destination or hotel.

## Intended use

Educational sentiment-classification experiments with an explicit license decision, fixed splits and tests for empty, uncertain and multilingual inputs. Do not use for high-stakes decisions or unverified factual claims.
