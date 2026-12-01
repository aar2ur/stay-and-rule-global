# Google Colab Execution Evidence

This report preserves the verified result summary from the completed Google Colab execution. It is separate from the local experiment reports and must not be used to overwrite them.

## Runtime and reproducibility checks

- Python: 3.13.18.
- Platform: Linux CPU.
- Pinned ML package versions: matched `requirements-lock.txt`.
- Bottleneck: upgraded to `>=1.5.0`; the runtime was restarted before execution.
- Raw Hotel Booking Demand SHA-256: verified.
- All 24 tuning configurations: completed.
- Leakage assertions: passed.
- World Bank ICP verification assertions: passed.

## Dataset stages

| Stage | Records |
|---|---:|
| Validation training | 73,116 |
| Validation eligible | 9,462 |
| Final training | 87,013 |
| Untouched test | 17,735 |

## Tuning and frozen model

| Item | Validation MAE |
|---|---:|
| Colab best XGBoost config 07 | 17.035837527766738 |
| Frozen XGBoost config 05 | 17.181233138344652 |

Config 05 remains frozen by approval. The fact that config 07 won in Colab is recorded as a reproducibility discrepancy, not as a new model-selection decision.

## Final untouched-test evaluation

| Model | MAE | RMSE | R² | MAE improvement |
|---|---:|---:|---:|---:|
| Frozen XGBoost config 05 | 32.7555 | 42.7666 | 0.4363 | 8.5119% |
| Linear Regression baseline | 35.8030 | 49.2694 | — | — |

- RMSE improvement over baseline: 13.1984%.
- Negative predictions: 0.
- Non-finite predictions: 0.

## Interpretation

The Colab run successfully reproduced the frozen model's quality-level test behavior. It did not reproduce the exact local tuning winner: local results favored config 05, while Colab results favored config 07. Therefore, exact tuning reproducibility is not claimed. The local accepted reports remain unchanged, and no international validation metrics are inferred from this run.
