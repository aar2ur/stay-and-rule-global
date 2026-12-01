# Model Card: Frozen Historical ADR Estimator

## Model summary

- Model: XGBoost regression, frozen configuration 05.
- Purpose: educational estimation of historical Portuguese hotel ADR.
- Target: `adr`.
- Country adjustment: a separate World Bank ICP 2021 post-processing heuristic in `ml/price_adjustment.py`; it is not part of the trained estimator.
- Export status: complete. The serialized fitted pipeline is stored locally under `models/` and is excluded from Git.

## Selected configuration

```text
n_estimators=200
max_depth=4
learning_rate=0.05
subsample=0.8
colsample_bytree=0.8
reg_lambda=1.0
objective=reg:squarederror
eval_metric=rmse
n_jobs=-1
random_state=42
```

## Required model inputs

The model uses the following features available before booking confirmation:

`hotel`, `lead_time`, `arrival_date_month`, `arrival_date_day_of_month`, `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies`, `meal`.

Post-booking and leakage-prone fields are excluded, including `reservation_status`, `reservation_status_date`, `company`, `agent` and `country`.

## Training and evaluation

- Dataset: Hotel Booking Demand, two Portuguese hotels.
- Historical arrival period: July 2015 through August 2017.
- Final eligible training records: 87,013.
- Untouched chronological test records: 17,735.
- Split rule: chronological availability-aware split; label availability filtering was applied to training subsets only.
- Accepted test metrics: MAE 32.8302, RMSE 42.8336, R² 0.4345.
- Baseline comparison: MAE improvement over Linear Regression was 8.3033%.
- Random seed: 42 wherever supported.

### Colab reproduction

A separate Colab execution reproduced the frozen config 05 pipeline on Python 3.13.18/Linux CPU after installing the pinned ML packages, `bottleneck>=1.5.0`, and restarting the runtime. The run used the same dataset checksum, feature design, availability-aware subsets and frozen hyperparameters. Colab test results were MAE 32.7555, RMSE 42.7666, R² 0.4363, with 8.5119% MAE improvement over its Linear Regression baseline. No negative or non-finite predictions were observed.

This is successful reproduction of frozen model quality, not exact numerical or tuning-selection reproducibility. Colab config 07 had the lowest validation MAE (17.035837527766738), while config 05 achieved 17.181233138344652. Config 05 remains frozen by approval; test results were not used to change it. The local tuning table and local accepted evaluation remain authoritative for the local experiment and were not overwritten by Colab results.

The complete 24-configuration tuning table is preserved in [`reports/tuning_results.csv`](./tuning_results.csv), and the executed experiment with tables, plots, leakage assertions and final diagnostics is preserved in [`notebooks/ml_experiments.ipynb`](../notebooks/ml_experiments.ipynb). The notebook's tuning timing includes fitting plus train and validation prediction calls.

The tuning timing should not be interpreted as estimator fitting time alone.

The reproducibility discrepancy and its warning-based handling are documented in [`break_log.md`](./break_log.md) and [`colab_execution_evidence.md`](./colab_execution_evidence.md).

The inference API validates calendar-aware arrival dates, malformed categorical values, finite numeric values and integer-valued counts. It warns, without rejecting, when valid numeric inputs fall outside the frozen training ranges. The ranges are recorded in the tracked model metadata.

## Country adjustment and validation status

The adjustment is:

```text
adjusted_adr = predicted_portugal_adr * (country_price_index / portugal_price_index)
```

The ICP indicator covers the `RESTAURANTS AND HOTELS` category, not hotel-specific ADR. The index is historical (2021) and does not establish live hotel prices or international prediction accuracy.

Independent international price validation is deferred, not successfully completed. The feasibility study identified insufficient comparability, incomplete metadata, temporal mismatch and unverified licensing. No international validation metrics are reported.

## Limitations

- The training data covers only two Portuguese hotels and is not representative of the five MVP countries.
- Chronological and availability-aware filtering can introduce selection bias because earlier-observable labels may differ from later-observable labels.
- Historical distribution shift, currency interpretation and seasonality limit current-use claims.
- Expensive bookings may be underpredicted, as documented in the final notebook diagnostics.
- The ICP adjustment is an approximate historical economic estimate, not a validated country-specific hotel model.
- The artifact is reproducibly recreated from the frozen notebook procedure by `ml/export_model.py`; it remains a local binary and is not committed to Git.

## Reproduction and loading

Run the following command from the project root to reproduce the frozen pipeline and export it after metric verification:

```powershell
.venv\Scripts\python.exe -m ml.export_model
```

The command performs no tuning and does not modify the raw CSV. It writes `models/stay_rule_global_xgboost.joblib` and its metadata file. The binary is excluded from Git; teammates should recreate it with the command above or use an approved artifact-sharing mechanism.

For inference, call `predict_adr` from `ml/predict.py`. The function validates all required pre-booking features and returns `predicted_portugal_adr`, `adjustment_factor` and `adjusted_adr` separately. The country adjustment remains outside the fitted estimator.
