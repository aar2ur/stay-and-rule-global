# Contemporary Hotel-Price Pilot: Feasibility Check

## Decision

The feasibility check found genuine public asking-price observations for
Lisbon, Istanbul, Paris and Bangkok. A small Bishkek source was also found,
but its displayed examples use two-night stays and do not match the required
30-day, one-night protocol. The available evidence is therefore not yet a
comparable five-country validation sample.

No independent validation CSV or model metrics are created at this stage.
The prices below are feasibility evidence only and must not be used as
historical ADR ground truth.

## Search conditions and timestamps

- Project check date: 2026-12-01.
- The public rate-shop pages report their own measurement date as 2026-11-21.
- The intended stay was approximately 30 days after collection. The pages
  below use different selected nights, so they are not treated as one
  standardized experiment.
- Target occupancy was two adults and one night where the source stated it.

## Genuine public examples

| Country | City | Property | Category shown by source | Stay | Advertised nightly rate | Currency | Source measurement | Comparable status |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| Portugal | Lisbon | Verride Palacio Santa Catarina - Relais & Chateaux | Hotel, 5-star | 2026-12-31 to 2027-01-01 | 652 | EUR | 2026-11-21 | Incomplete metadata |
| Portugal | Lisbon | Lisbon Chiado Hotel & Spa | Hotel, 5-star | 2026-12-31 to 2027-01-01 | 555 | EUR | 2026-11-21 | Incomplete metadata |
| Kyrgyzstan | Bishkek | Hotel Aisha Hotel | 3-star | 2026-12-25 to 2026-12-27, 2 nights | 58/night | USD | 2026-11-27 | Not standardized |
| Kyrgyzstan | Bishkek | Duo Hotel by Futuro Hotel | 4-star | 2026-12-25 to 2026-12-27, 2 nights | 66/night | USD | 2026-11-27 | Not standardized |
| Turkey | Istanbul | The Peninsula Istanbul | Hotel, 5-star | 2026-12-25 to 2026-12-26 | 978 | USD | 2026-11-21 | Incomplete metadata |
| Turkey | Istanbul | Ciragan Palace Kempinski Istanbul Hotel | Hotel, 5-star | 2026-12-25 to 2026-12-26 | 792 | USD | 2026-11-21 | Incomplete metadata |
| France | Paris | Duquesne Eiffel Hotel | Hotel, 4-star | 2026-12-31 to 2027-01-01 | 592 | EUR | 2026-11-21 | Incomplete metadata |
| France | Paris | Hôtel Villa Romantic & Spa | Hotel, 4-star | 2026-12-31 to 2027-01-01 | 519 | EUR | 2026-11-21 | Incomplete metadata |
| Thailand | Bangkok | Ramada Plaza by Wyndham Bangkok Menam Riverside | Hotel, 5-star | 2026-12-31 to 2027-01-01 | 1,359 | USD | 2026-11-21 | Incomplete metadata |
| Thailand | Bangkok | The Salil Hotel Riverside Bangkok | Hotel, 5-star | 2026-12-31 to 2027-01-01 | 1,349 | USD | 2026-11-21 | Incomplete metadata |

Sources: [Lisbon rate shop](https://bedandmarket.com/en/market/lisbon?noc=2026-12-31),
[Istanbul rate shop](https://bedandmarket.com/en/market/istanbul?noc=2026-12-25),
[Paris rate shop](https://bedandmarket.com/en/market/paris?noc=2026-12-31),
[Bangkok rate shop](https://bedandmarket.com/en/market/bangkok?noc=2026-12-31), and
[Bishkek recent rates](https://helloaxel.com/en/hotels/destinations/bishkek).

The rate-shop source explicitly describes these values as public asking prices,
not realized transaction prices. Its pages state two adults and one night for
the Lisbon, Istanbul, Paris and Bangkok rate shops. The Bishkek page reports
recent two-night examples and compares public rates from other platforms.

## Why this is not yet a validation dataset

The displayed prices do not provide a complete, reliable value for several
required model inputs:

- `meal` is not consistently specified;
- cancellation policy varies and is not consistently captured in the public
  rate-shop rows;
- taxes and mandatory fees are not consistently itemized;
- the source category `Hotel, 4-star` cannot be silently converted to the
  model's `hotel` value `City Hotel`;
- observed check-in dates differ across countries;
- exchange-rate source and conversion date have not yet been fixed;
- source redistribution/licensing terms for the rate-shop rows and underlying
  booking pages have not been verified for a project CSV;
- the rates are advertised nightly prices, not realized historical ADR.

Because these gaps affect the model input and target definition, the rows are
not stored as independent validation evidence and no predictions or metrics
are calculated.

## Additional technical blocker

The project currently contains no exported XGBoost pipeline under `models/`.
The frozen pipeline exists only in the executed notebook state. Since model
export is explicitly deferred and retraining is prohibited, this feasibility
stage cannot produce predictions without violating the approved workflow.

## Required next collection protocol

Before collecting the full approximately 20 observations per country, freeze:

1. one check-in date at exactly 30 days from the collection date;
2. two adults, zero children, zero babies, one room and one night;
3. a defined hotel-only category, excluding apartments, hostels and B&Bs;
4. a meal rule, preferably room-only or breakfast-included, with unknown kept
   as missing rather than inferred;
5. a cancellation rule, such as free cancellation until a stated deadline;
6. a tax/fee rule and a currency conversion source/date;
7. an allowed source and permission to retain the observation fields.

For every row, preserve all original values and record missing values as
missing. Do not map hotel stars, city, meal or cancellation into the trained
feature schema unless the mapping is explicitly approved and documented.

## Conclusion

The pilot is technically feasible for collecting contemporary advertised
prices, but not yet feasible as a defensible five-country model validation
dataset. The recommended next step is to resolve source permissions and the
standardized booking protocol, then collect the sample. Any later comparison
must be labelled contemporary and exploratory, not evidence of historical
international ADR accuracy.
