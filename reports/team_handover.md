# Stay & Rule Global — Team Handover

This handover is for a clean Windows clone. It does not redistribute raw restricted datasets, model binaries, GGUF weights or generated indexes.

## 1. Clone and environment

```powershell
git clone https://github.com/aar2ur/stay-and-rule-global.git
cd stay-and-rule-global
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-app-lock.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-rag-lock.txt
.\.venv\Scripts\python.exe -m pip check
```

Verified development target: Python **3.12.10** on Windows. Use the lock files; do not silently upgrade frozen packages.

## 2. Dataset acquisition

### ML

Obtain the Hotel Booking Demand CSV from the source documented in [hotel_booking_demand.md](./dataset_cards/hotel_booking_demand.md). Save it as `data/raw/hotel_bookings.csv`. Verify the SHA-256 recorded in [reports/checksums.sha256](./checksums.sha256). The file is ignored by Git.

### NLP

Obtain Zenodo record 1219899 (`b.csv`) under its documented CC BY-NC 4.0 terms. Save it as `data/raw/b.csv`; verify the MD5 and SHA-256 in [tripadvisor_hotel_reviews.md](./dataset_cards/tripadvisor_hotel_reviews.md). Do not redistribute the raw file without permission.

## 3. Reconstruct ML and NLP artifacts

```powershell
.\.venv\Scripts\python.exe -m ml.export_model
.\.venv\Scripts\python.exe -m nlp.train_sentiment
.\.venv\Scripts\python.exe -m nlp.evaluate_sentiment
```

The ML export recreates the frozen XGBoost pipeline and writes the ignored `models/stay_rule_global_xgboost.joblib`. NLP writes the ignored sentiment artifact. Compare metrics and metadata with [model_card.md](./model_card.md) and [nlp_experiment.json](./nlp_experiment.json).

## 4. Rebuild the RAG index

The corpus is tracked and protected by [documents/manifest.json](../documents/manifest.json).

In a fresh clone, prepare the pinned tokenizer before building the index or generating grounded answers:

```powershell
python -m rag.answer_cli --prepare-tokenizer
```

```powershell
.\.venv\Scripts\python.exe -m rag.cli download-model
.\.venv\Scripts\python.exe -m rag.cli build --as-of 2026-12-02
.\.venv\Scripts\python.exe -m rag.cli search --method dense --destination PRT --citizenship USA --passport-type ordinary --purpose tourism --query "What passport validity rule applies?"
```

Generated model cache, SQLite/NumPy index and staging files remain outside Git. Validate the manifest before using the index.

## 5. LM Studio

Install LM Studio manually. Download the approved Qwen3-4B-Instruct-2507 GGUF Q4_K_M model. Start the local API only on loopback and load:

```powershell
lms load qwen3-4b-instruct-2507 --gpu max --context-length 2048 --parallel 1 --identifier stay-rule-qwen3-4b-q4km --ttl 3600
```

Expected API: `http://127.0.0.1:1234/v1`.

Verify:

```powershell
Invoke-WebRequest http://127.0.0.1:1234/v1/models
lms ps
```

Do not expose the endpoint publicly and do not load duplicate model instances on low-memory hardware.

## 6. Start Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501/`. The application has four workflows: Accommodation estimate, Review sentiment, Travel & Regulations and Combined assistant.

## 7. Tests and verification

```powershell
node tests/ui_request_lifecycle.mjs
.\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider
.\.venv\Scripts\python.exe -m pip check
git diff --check
```

Expected current result: **378 passed, 4 existing ML extrapolation warnings**.

## 8. Troubleshooting

- Missing ML/NLP artifact: reacquire the licensed input and rerun the reconstruction command.
- `Index corpus is stale`: verify tracked corpus bytes and rebuild only after manifest validation.
- LM Studio service error: check `lms ps`, `/v1/models`, model ID and loopback port; ML/NLP workflows should remain usable.
- RAG clarification/abstention: verify ordinary-passport/tourism scope and provide missing dates, history or document details.
- Russian numeric refusal: preserve the safety guard; do not weaken it to increase answer rate.
- Browser runtime error involving `dataset`: ensure the committed [ui/app.js](../ui/app.js) does not assign to the read-only DOM `dataset` property.

## 9. Teammate verification checklist

Each teammate should independently:

- clone and create the environment;
- run `pip check` and the full test suite;
- reconstruct or verify their required local artifacts;
- start LM Studio and Streamlit;
- run all four workflows;
- demonstrate one successful answer, one invalid/uncertain input and one safe RAG abstention;
- explain the difference between retrieval metrics, semantic answer review and ML price estimates;
- record their own evidence and issues for Client Day.
