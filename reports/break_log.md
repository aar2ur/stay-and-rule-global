# Break Log

## Colab tuning-selection discrepancy

### Symptom

The local experiment selected XGBoost config 05 by validation MAE. A fresh Google Colab execution completed all 24 tuning configurations but selected config 07 instead:

- Local config 05 validation MAE: 17.037756931092868.
- Local config 07 validation MAE: 17.307520888527513.
- Colab config 05 validation MAE: 17.181233138344652.
- Colab config 07 validation MAE: 17.035837527766738.

### Verified facts

- Both environments used the verified Hotel Booking Demand dataset checksum.
- Validation training size was 73,116 and validation eligible size was 9,462.
- Final training size was 87,013 and untouched test size was 17,735.
- Feature selection, preprocessing, chronological split, label-availability filtering, tuning grids and estimator parameters were preserved.
- Local Python was 3.12.10; Colab Python was 3.13.18 on Linux CPU.
- Colab used the pinned ML package versions, upgraded `bottleneck` to at least 1.5.0 and restarted the runtime.

### Root-cause status

The exact numerical cause is not proven. Python version, operating system, CPU/OpenMP execution, transitive numerical dependencies and parallel XGBoost reductions are plausible contributors. The discrepancy is not evidence of a changed ML methodology.

### Fix and decision

Section 36 of the generated Colab notebook now uses warning-based reproducibility checks. It records the verified Colab reference MAE values and warns when the observed winner differs, while preserving approved frozen config 05. The previous failing assertion that config 05 must be the validation winner was removed from the generated Colab copy only.

### Impact

The frozen model and hyperparameters were not changed. Colab successfully reproduced the frozen model's quality-level test performance, but exact tuning-selection reproducibility is not claimed. Colab results are stored separately and do not replace the local tuning table or accepted local test metrics.
