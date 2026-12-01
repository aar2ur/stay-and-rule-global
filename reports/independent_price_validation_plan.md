# Independent Hotel-Price Validation Plan

## Scope

This document defines a validation study for comparing the frozen Portuguese
ADR model with its ICP-adjusted estimates in Portugal, Kyrgyzstan, Turkey,
France and Thailand. No synthetic prices are included, and no validation data
may be used to tune the regression model or the ICP adjustment factor.

## Source assessment

| Source | Coverage and value | Main limitation and access note |
| --- | --- | --- |
| [Statistics Portugal (INE) 2021 bulletin](https://www.ine.pt/ine_novidades/BME_jul%202022_EN/36/) | Reports official Portuguese tourism accommodation ADR/RevPAR statistics for 2021. This is the strongest historical aggregate benchmark for the source country. | Aggregate statistics are not row-level observations with all model inputs; coverage includes tourist accommodation categories beyond the original two Portuguese hotels. |
| [Eurostat HICP hotels and restaurants](https://ec.europa.eu/eurostat/databrowser/product/page/TEICP110) | Harmonised monthly price-index series for EU countries, including Portugal and France. Useful for temporal context and a sensitivity check around 2021. | It is a price index, not observed room-level ADR. It cannot by itself validate an individual prediction. |
| [INSEE hotel attendance data](https://www.insee.fr/fr/statistiques/2015412) | Official French hotel establishments, rooms, occupancy and overnight-stay statistics by category and region. | The public table is mainly supply and occupancy aggregates; room-level ADR is not guaranteed in the same table. Verify the downloadable series before treating it as a target. |
| [National Statistical Committee of the Kyrgyz Republic tourism publication](https://stat.gov.kg/en/publications/sbornik-turizm-v-kyrgyzstane/) | Official annual publication covering accommodation, tourism prices and tariffs, with regional coverage. The open-data portal states a CC BY-NC-SA 4.0 license for its open datasets. | The publication is an aggregate statistical source and may not expose room-level ADR with the requested feature schema. Confirm the exact table and license for any downloaded file. |
| [TURKSTAT tourism statistics](https://veriportali.tuik.gov.tr/en/press/54158) | Official Turkish tourism statistics provide accommodation and tourism expenditure context. | Average expenditure per night is not the same as hotel room ADR; use only if the metadata explicitly identifies room revenue and occupied rooms. |
| [Thailand Statistical Yearbook 2024, Table 17.1](https://www.nso.go.th/public/e-book/Statistical-Yearbook/SYB-2024/60/) | Official national series includes accommodation occupancy and average room rental rate, with annual historical coverage including 2021. | National/region-level averages are not property-level observations and may use a different accommodation universe than the Portuguese dataset. |
| [World Bank reproducibility package](https://reproducibility.worldbank.org/catalog/57/study-description) | Contains a documented hotel-listing collection protocol for 6,262 hotels in ten European cities. It demonstrates a reproducible contemporary listing-price design and has a documented access policy. | Booking.com data cannot be redistributed according to the package metadata, and the cities do not cover all five approved countries. Use the protocol as methodological precedent, not as a copied validation dataset. |

The World Bank ICP 2021 index remains an economic scaling proxy. Its
`1111000: RESTAURANTS AND HOTELS` category is broader than hotel ADR and is not
independent hotel-price evidence.

## Recommended study design

The most feasible university-project design is a small contemporary pilot,
combined with official historical aggregate benchmarks where available:

1. Collect approximately 20 public hotel listing observations per country,
   using the same collection date, search lead time, one-night stay, two
   adults, one room, and the same cancellation and breakfast filters.
2. Use one city per country for the first pilot and state the city explicitly;
   expand to two or three cities only if the team can preserve the same
   protocol. A single city cannot represent a national market.
3. Stratify each country sample across accommodation category (for example,
   budget, midscale and upscale) and weekdays versus weekends. Record the
   selection rule before viewing prices to reduce cherry-picking.
4. Prefer official statistics or a permitted research data-access channel.
   Do not redistribute scraped booking-platform data when the platform terms
   prohibit it. If a listing source is used, retain only the fields allowed by
   its terms and document the access date and permission basis.
5. Treat the pilot as contemporary validation. It is not a historical 2021
   validation unless the observation dates and economic context match 2021.

If a comparable historical row-level source cannot be licensed for all five
countries, report country-level official statistics separately and label the
row-level pilot as contemporary and exploratory.

## Required validation CSV schema

Each row must represent one comparable room-night quote or one clearly
documented official observation. Required columns are:

```text
observation_id
country
city
hotel_name_or_anonymized_id
accommodation_category
hotel_stars
hotel
lead_time
arrival_date_month
arrival_date_day_of_month
stays_in_weekend_nights
stays_in_week_nights
adults
children
babies
meal
observed_adr
currency
price_unit
tax_amount
tax_included
fees_amount
fees_included
breakfast_included
cancellation_policy
source_url
source_name
collection_date
check_in_date
check_out_date
room_type_description
availability_status
license_or_permission_note
notes
```

`observed_adr` must be the comparable one-room, one-night accommodation price.
The source currency and all taxes/fees must be preserved. EUR conversion, if
used for evaluation, must be reproducible with the named exchange-rate source
and conversion date. The model's current features do not include city, stars,
room type or cancellation policy, so these fields are for comparability,
stratification and bias analysis rather than silently adding model inputs.

## Evaluation protocol

For every observation, create two predictions from the same frozen Portuguese
model output:

```text
unadjusted_prediction = predicted_portugal_adr
adjusted_prediction = predicted_portugal_adr * (country_pli / portugal_pli)
```

Convert both predictions and `observed_adr` to the same currency and price
unit before calculating metrics. Report results overall and separately by
country, city, accommodation category and price quartile:

- MAE: mean absolute error in the chosen currency;
- RMSE: root mean squared error, emphasizing large errors;
- MdAPE: median absolute percentage error, excluding observations with zero
  observed ADR and reporting the exclusion rule.

Do not fit a new model, refit preprocessing, tune XGBoost, or alter ICP
coefficients using these observations. The pilot is an external evaluation
set. Report confidence intervals or bootstrap intervals only as descriptive
uncertainty summaries, not as evidence of causal accuracy.

## Limitations and bias risks

- Contemporary listing prices do not match the Hotel Booking Demand period or
  ICP 2021 exactly; inflation, exchange rates, COVID-19 recovery and seasonality
  create distribution shift.
- Public listings are advertised prices, not necessarily realized transaction
  prices, and may differ in taxes, fees, cancellation conditions and breakfast.
- Twenty observations per country are useful for a teaching pilot but are not
  representative national samples.
- One-city sampling creates geographic selection bias.
- Search ranking, availability and platform coverage can overrepresent chains,
  tourist districts or properties with online distribution.
- Official aggregate ADR or room-rate statistics use a different sampling frame
  and cannot be treated as row-level ground truth.
- Licensing and platform terms must be checked before storing or redistributing
  any observation or hotel identifier.

The final report must distinguish verified historical aggregate statistics,
licensed row-level observations and unvalidated estimates. It must not claim
international prediction accuracy unless the independent observations have
actually been collected under this protocol.
