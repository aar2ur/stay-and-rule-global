# Dataset Card: World Bank ICP 2021

## Summary

The selected indicator is the 2021 `Price level index (World = 100)` for ICP classification `1111000: RESTAURANTS AND HOTELS`. The official metadata describes this heading as covering catering services and accommodation services. The local CSV uses Portugal as the reference country for the planned historical adjustment.

## Official source and metadata

- Official DataBank source: [ICP 2021 DataBank](https://databank.worldbank.org/source/icp-2021/).
- Official catalog record: [International Comparison Program 2021](https://datacatalog.worldbank.org/search/dataset/0066092/international-comparison-program-2021).
- Indicator/series code: `PX.WL` — `Price level index (World = 100)`.
- Classification code: `1111000` — `RESTAURANTS AND HOTELS`.
- Reference year: `2021`.
- Official export metadata: `Last Updated: 08/04/2024` as displayed in the downloaded DataBank CSV; the date format is retained as displayed.
- Official filtered CSV export URL used for verification: `https://databank.worldbank.org/AjaxDownload/FileDownloadHandler.ashx?filename=P_42166939-558d-4098-a387-333254e54cc5.zip&filetype=CSV&language=en&displayfile=P_Data_Extract_From_ICP_2021.zip`.
- License: public dataset, [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) according to the World Bank Data Catalog.

## Verified values

| Country | Code | Official value | Local CSV value | Result |
| --- | --- | ---: | ---: | --- |
| Portugal | PRT | 93.9254471920877 | 93.93 | Match after rounding to 2 decimals |
| Kyrgyz Republic | KGZ | 50.2967154997316 | 50.30 | Match after rounding to 2 decimals |
| Turkiye | TUR | 68.9403458837759 | 68.94 | Match after rounding to 2 decimals |
| France | FRA | 157.62034610219 | 157.62 | Match after rounding to 2 decimals |
| Thailand | THA | 41.6242095069132 | 41.62 | Match after rounding to 2 decimals |

The local file was not changed because all stored two-decimal values agree with the official export. The small unrounded differences are rounding residuals, not source discrepancies.

## Intended use and limitations

The planned formula is `adjusted_adr = predicted_adr * (country_price_index / portugal_price_index)`. This is a post-processing heuristic, not a country-trained ML model. ICP values are international estimates and broad price-level indices, not hotel-specific prices, live booking quotes or a guarantee of relative ADR. They combine catering and accommodation services and do not encode hotel category, date, season, room type, taxes or booking channel.

## Potential bias and validation requirement

Coverage, expenditure weights, price collection and PPP methodology can differ from the hotel market relevant to a particular traveler. The adjustment must be validated separately against independent hotel-price observations for each destination, with errors reported separately from the ML model. If defensible independent validation is unavailable, outputs must be labelled approximate historical estimates.
