# Stay & Rule Global

Country-aware AI travel assistant for an approved university GenAI team project.

## Goal

Combine accommodation price estimation, hotel review sentiment analysis and document-grounded travel guidance in one Streamlit application. Text generation will use a local OpenAI-compatible server provided by LM Studio.

## MVP destinations

The initial MVP covers Portugal, Kyrgyzstan, Turkey, France and Thailand.

## Planned modules

| Module | Approach | Status |
| --- | --- | --- |
| ML | Hotel Booking Demand or a suitable international replacement | Dataset feasibility pending |
| Country adaptation | Post-processing economic adjustment in `ml/price_adjustment.py` | Preliminary formula selected; source and validation pending |
| NLP | TripAdvisor Hotel Reviews sentiment classification | Candidate selected |
| RAG | Official country documents and local Qwen3 4B through LM Studio | Integration pending |
| UI | Streamlit | Planned |

## Preliminary economic dataset

`data/country_price_index.csv` is intended to contain World Bank ICP 2021 Restaurant and Hotels Price Level Index values. Portugal is the reference country.

The planned historical estimate is:

```text
adjusted_adr = predicted_adr * (country_price_index / portugal_price_index)
```

This is a post-processing economic adjustment, not a separately trained ML model. The source values, license and exact indicator metadata still require final verification. Estimates for countries outside the training distribution must be independently validated and presented as approximate historical estimates, not live booking prices.

## Planned dependencies

The initial dependency plan includes Streamlit, pandas, NumPy, scikit-learn, XGBoost, joblib, requests, the OpenAI-compatible client for LM Studio, Jupyter tooling, RAG document and retrieval libraries, pytest and Ruff. Exact versions will be pinned after environment setup and dataset feasibility research. Dependencies have not been installed yet.

## Team

- Arthur: ML and country price adaptation
- Abdumalik: RAG
- Sabyr: NLP and UI
- All members: integration, testing and defense

## Important limitations

Historical Portuguese hotel data cannot establish accurate current prices in other countries. Travel rules depend on citizenship, destination and date. This is an educational assistant, not a live booking or official immigration service.

## Getting started

Development is at the preparation stage. See `AGENTS.md` for the workflow. Python 3.12.10 is the selected development version. Installation and run commands will be documented after environment setup.
