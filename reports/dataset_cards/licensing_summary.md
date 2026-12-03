# Dataset and Source Licensing Summary

This English summary complements the detailed dataset cards. It records confirmed licenses separately from unresolved redistribution questions.

| Asset | Confirmed basis | What is retained in Git | Unresolved restriction |
|---|---|---|---|
| Hotel Booking Demand | Publication is open access under CC BY 4.0; the download mirror's independent redistribution terms must still be checked | Metadata, scripts and documentation only | Raw CSV is ignored and must be obtained separately before reconstruction |
| TripAdvisor Hotel Reviews | Zenodo release 1219899 records CC BY-NC 4.0 with attribution | Dataset metadata, checksums and evaluation reports | Kaggle page licensing was not independently confirmed; raw CSV and trained binary are not redistributed |
| World Bank ICP 2021 | World Bank catalog records Creative Commons Attribution 4.0 | Small verified country-index CSV and attribution | Index is a broad historical estimate, not hotel-level validation or live pricing |
| European Commission / Your Europe | Relevant EU-owned material is documented as CC BY 4.0 subject to notices and third-party exclusions | Factual summaries, attribution and short evidence excerpts | Full pages, logos and third-party content are not copied |
| National ministries, embassies and legal portals | Authority and source URLs were verified; license status is recorded per source in [source_registry.json](../../documents/source_registry.json) | Project-authored factual summaries, metadata and permitted short excerpts | Several sources reserve rights or provide no explicit reuse permission; full documents are not redistributed |

## Operating rule

An authoritative URL does not itself grant redistribution permission. `answer_eligible=true` means that the evidence, applicability, review state and retained material passed the project's documented checks; it does not mean that the full source may be copied. Re-check source terms before publishing outside this educational repository.
