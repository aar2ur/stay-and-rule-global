# Stay & Rule Global

Country-aware AI travel assistant for an approved university GenAI team project.

## Goal

Combine accommodation price estimation, hotel review sentiment analysis and document-grounded travel guidance in one Streamlit application. Text generation will use a local OpenAI-compatible server provided by LM Studio.

## MVP destinations

The initial MVP covers Portugal, Kyrgyzstan, Turkey, France and Thailand.

## Planned modules

| Module | Approach | Status |
| --- | --- | --- |
| ML | Hotel Booking Demand with Linear Regression, Random Forest and XGBoost comparison | Frozen XGBoost pipeline exported and inference-tested |
| Country adaptation | Post-processing economic adjustment in `ml/price_adjustment.py` | Implemented with verified ICP values; independent international validation deferred |
| NLP | TripAdvisor Hotel Reviews sentiment classification with TF-IDF and Logistic Regression | Trained and evaluated on the Zenodo release |
| RAG | Official country documents and local Qwen3 4B through LM Studio | Integration pending |
| UI | Streamlit | Price estimation and review sentiment screens |

## Verified preliminary economic dataset

`data/country_price_index.csv` contains the World Bank ICP 2021 `Price level index (World = 100)` for classification `1111000: RESTAURANTS AND HOTELS`, reference year 2021. The five values were checked against an official DataBank CSV export on 2026-12-01. The local file stores values rounded to two decimal places; all five rounded values match the official export.

Official source: [World Bank ICP 2021 DataBank](https://databank.worldbank.org/source/icp-2021/). The World Bank Data Catalog marks the dataset as public and licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). The official export identifies the classification as covering catering and accommodation services. World Bank describes ICP results as estimates and not national official statistics; they must not be presented as live hotel quotes.

The planned historical estimate is:

```text
adjusted_adr = predicted_adr * (country_price_index / portugal_price_index)
```

This is a post-processing economic adjustment, not a separately trained ML model. It is a historical heuristic. Estimates for countries outside the training distribution must be presented as approximate historical estimates, not live booking prices.

Independent international price validation is deferred, not successfully completed. The feasibility study found insufficient comparability, incomplete booking and tax metadata, a temporal mismatch between the historical model and contemporary advertised rates, and unverified redistribution licensing for the candidate sources. No international validation CSV or international accuracy metrics are claimed. See the [feasibility report](./reports/independent_price_validation_feasibility.md).

## Dataset documentation

Dataset cards with sources, licenses, schemas, targets, limitations and bias notes are stored in [`reports/dataset_cards/`](./reports/dataset_cards/):

- [`hotel_booking_demand.md`](./reports/dataset_cards/hotel_booking_demand.md)
- [`tripadvisor_hotel_reviews.md`](./reports/dataset_cards/tripadvisor_hotel_reviews.md)
- [`world_bank_icp_2021.md`](./reports/dataset_cards/world_bank_icp_2021.md)

The verified public download page for the ML candidate is the [Hotel Booking Demand article and repository reference](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/) and the reproducible [TidyTuesday CSV mirror](https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv).

The sentiment classifier uses the Zenodo `v1` release under CC BY-NC 4.0. The training report records the input checksum, preprocessing and test results. [Zenodo release](https://zenodo.org/records/1219899) · [NLP training report](./reports/nlp_experiment.md)

## Initial dependencies

The local Python environment uses the ML and notebook versions from `requirements-lock.txt`. `requirements.txt` also pins Streamlit for the application.

## Team

- Arthur: ML and country price adaptation
- Abdumalik: RAG
- Sabyr: NLP and UI
- All members: integration, testing and defense

## Important limitations

Historical Portuguese hotel data cannot establish accurate current prices in other countries. Travel rules depend on citizenship, destination and date. This is an educational assistant, not a live booking or official immigration service.

## Getting started

The historical ML experiment, availability-aware preprocessing, controlled tuning, frozen test evaluation and reproducible pipeline export are complete. Independent international price validation is deferred as documented above. See [`AGENTS.md`](./AGENTS.md) for the workflow. Python 3.12.10 is the selected development version.

### Run the price and review screens

Run the commands from the repository root in PowerShell. Create `.venv` with Python 3.12 if you do not already have it. Install the application snapshot to reproduce the verified Windows Python 3.12.10 environment. It includes transitive dependencies and notebook/test tools; it is not a cross-platform resolver lock. The frozen ML experiment still uses the unchanged requirements-lock.txt.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app-lock.txt
```

For the **price screen**, place Arthur's frozen artifact at `models/stay_rule_global_xgboost.joblib`. You can also reproduce it by following the export instructions below.

For the **review screen**, download `b.csv` from Zenodo record 1219899 and place it at `data/raw/b.csv`. The training command checks the CSV checksum, prints the test metrics and saves `models/stay_rule_sentiment.joblib`. [Zenodo release](https://zenodo.org/records/1219899) · [Review data and metrics](./reports/nlp_experiment.md)

```powershell
.\.venv\Scripts\python.exe -m nlp.train_sentiment
```

With both model files in place, run the test suite and start Streamlit. The terminal prints the link to the local app.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

## Reproduce and use the exported model

The exported artifact is stored locally at `models/stay_rule_global_xgboost.joblib` and is intentionally excluded from Git because model binaries can be large and environment-specific. The corresponding metadata is stored in `models/stay_rule_global_xgboost.metadata.json`; both files can be recreated by a teammate with:

```powershell
.venv\Scripts\python.exe -m ml.export_model
```

The command reads the unchanged `data/raw/hotel_bookings.csv`, reproduces the approved cleaning, chronological split, label-availability filtering and frozen XGBoost configuration, verifies the recorded test metrics, and then writes the artifact. It does not tune or select a new model.

Inference uses the reusable API in [`ml/predict.py`](./ml/predict.py). It returns the Portuguese model ADR, the ICP adjustment factor and the adjusted ADR as separate values:

```python
from ml.predict import predict_adr

result = predict_adr(
    {
        "hotel": "City Hotel",
        "lead_time": 30,
        "arrival_date_month": "July",
        "arrival_date_day_of_month": 15,
        "stays_in_weekend_nights": 0,
        "stays_in_week_nights": 1,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
    },
    "Thailand",
)
```

The model artifact is not committed or pushed. Teammates should obtain it by running the reproducible export command in the same environment, or through a separately approved artifact-sharing mechanism that preserves the metadata and license constraints.

The complete tuning table and executed experiment are preserved in [`reports/tuning_results.csv`](./reports/tuning_results.csv) and [`notebooks/ml_experiments.ipynb`](./notebooks/ml_experiments.ipynb) for the university submission.

### Google Colab reproducibility status

The Colab-compatible notebook is [`notebooks/ml_experiments_colab.ipynb`](./notebooks/ml_experiments_colab.ipynb). Its setup installs the pinned packages from `requirements-lock.txt`, skips `jupyter` and `ipykernel` because Colab already provides the notebook runtime, installs `bottleneck>=1.5.0`, and requires a runtime restart before executing the notebook from the beginning.

The verified Colab run used Python 3.13.18 on Linux CPU, passed the raw-data SHA-256 check, completed all 24 tuning configurations and passed leakage and World Bank ICP verification checks. Colab produced 73,116 validation-training records, 9,462 validation-eligible records, 87,013 final-training records and 17,735 untouched test records.

Colab selected XGBoost config 07 by validation MAE (17.035837527766738), while the approved frozen model remains config 05. Config 05 achieved validation MAE 17.181233138344652 in Colab and was preserved for final test evaluation. Therefore, exact tuning-selection reproducibility across local Python 3.12 and Colab Python 3.13 is not claimed. The frozen model's quality-level reproduction was successful: Colab test MAE was 32.7555, RMSE 42.7666, R² 0.4363, with 8.5119% MAE improvement over the Colab Linear Regression baseline.

The local accepted evaluation remains unchanged: MAE 32.8302, RMSE 42.8336 and R² 0.4345. Colab results are recorded separately and do not overwrite the local reports. See [`reports/colab_execution_evidence.md`](./reports/colab_execution_evidence.md) and [`reports/break_log.md`](./reports/break_log.md).

The raw training file can be reproduced from the verified [TidyTuesday CSV mirror](https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv):

```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/data/2020/2020-02-11/hotels.csv" -OutFile "data/raw/hotel_bookings.csv"
Get-FileHash data/raw/hotel_bookings.csv -Algorithm SHA256
```

The expected SHA-256 is recorded in [`reports/checksums.sha256`](./reports/checksums.sha256). Do not commit the raw CSV; verify the checksum before reproducing the model.

### `predict_adr` handover

The Streamlit integration should import `predict_adr` from [`ml/predict.py`](./ml/predict.py). Pass one mapping containing exactly the ten pre-booking features listed in the model card and a supported country name. The function validates categorical values, calendar dates, finite numeric values and integer-valued counts. It may emit `OutOfDistributionWarning` for valid values outside the observed frozen training ranges; these warnings are informative and do not block inference. The returned dictionary contains `predicted_portugal_adr`, `country`, `adjustment_factor` and `adjusted_adr`.

## NLP verification and artifact safety

Dataset provenance, licensing and schema: [NLP Dataset Card](./reports/dataset_cards/tripadvisor_hotel_reviews.md). Independent results, fixed protocol, per-class selective performance, timings and checksums: [NLP experiment](./reports/nlp_experiment.md) and [JSON evidence](./reports/nlp_experiment.json). Re-evaluate a trusted existing artifact without fitting or retuning:

```powershell
.\.venv\Scripts\python.exe -m nlp.evaluate_sentiment
.\.venv\Scripts\python.exe -m pip check
```

Load joblib files only from trusted sources: deserialization can execute code. Before installation/loading, compare `Get-FileHash models/stay_rule_sentiment.joblib -Algorithm SHA256` against the independently trusted experiment report. Structural validation is not a security sandbox. Use the application snapshot for compatible versions; after replacing a repaired artifact, restart Streamlit to clear cached models. Raw CSVs and binary artifacts remain ignored by Git.

Empty text and Cyrillic input are checked before model loading. Input errors and model errors have separate response types and retain request IDs. Missing/corrupt/incompatible models display a recoverable message. Submit buttons recover after matching server responses, synchronous/asynchronous send failures, or a 30-second response timeout; users can retry. A delayed server response can still arrive after a timeout; IDs keep older requests from replacing a newer response.

The Cyrillic heuristic does not reliably identify other non-English languages. There is no topic detector: unrelated text with familiar words may receive a confident label. Neutral-class test F1 is only 0.421390; overall accuracy and selective accuracy must not be interpreted as equal performance across classes. Model confidence is uncalibrated.

The pytest suite includes actual ML/NLP callback integration and five-country checks. The JavaScript lifecycle test uses installed Node.js with no npm packages and is skipped if Node.js is unavailable. These tests do not replace a full real-browser end-to-end check of Streamlit components.

## NLP experiment in Google Colab

Use [nlp_experiments_colab.ipynb](./notebooks/nlp_experiments_colab.ipynb) with the minimal source archive created by `python tools/prepare_nlp_colab.py`. No private GitHub access or pretrained artifact is required. The notebook runs the unchanged training module in a separate workspace and isolated NLP environment; the Colab kernel does not need restarting. Local model files are not overwritten.

Follow the [exact Colab instructions](./reports/nlp_colab_instructions.md). The clean notebook has no saved outputs; the [executed Colab notebook](./notebooks/nlp_experiments_colab_executed.ipynb) preserves the actual outputs. The hosted run used Linux CPU and Python 3.13.18, executed all 18 code cells without errors, and exactly matched all six local reference metrics. Training, evaluation and export took 22.233864492 seconds.

See the [Colab execution evidence](./reports/nlp_colab_execution_evidence.md), [original runtime report](./reports/nlp_colab/nlp_runtime_report.json) and [independent inspection](./reports/nlp_colab/verification.json). Exact aggregate metric reproduction was confirmed on this split; the Colab joblib has a different SHA-256 from the original local artifact, so binary identity is not claimed. The [earlier verification](./reports/nlp_colab_verification.json) remains the historical local preflight record. Original model binaries and the downloaded results ZIP remain outside Git staging; extracted text reports and plots are retained as reviewable evidence.
