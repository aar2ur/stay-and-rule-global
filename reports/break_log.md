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

## Frozen-corpus EOL checkout mismatch

### Symptom

After merging into `main` on Windows, protected checksums for `documents/.gitattributes` and `documents/evaluation/development.jsonl` failed, and the generated RAG index reported a stale corpus.

### Root cause

The repository had inconsistent Git EOL behavior for byte-protected files. CRLF/LF conversion changed file bytes without changing semantic JSON/JSONL content. The stale-index errors were downstream consequences of the corpus hash mismatch.

### Fix and verification

The corrective branch `fix/frozen-corpus-eol` added minimal tracked attributes enforcing CRLF for protected JSON/JSONL data and LF for Markdown/attribute files. The original frozen content was preserved; expected checksums were not weakened. Fresh-checkout verification was performed with `core.autocrlf=true`, `false` and `input`, followed by manifest and index validation.

## Frontend `dataset` runtime error

### Symptom

The entire Streamlit component failed in Chrome with `Cannot set property dataset of #<HTMLElement> which has only a getter`.

### Root cause

The UI component assigned `ui.dataset = ui.dataset || {}`. Real `HTMLElement.dataset` is a read-only accessor, so the assignment threw before the component mounted.

### Fix and verification

The assignment was removed from [ui/app.js](../ui/app.js). [tests/ui_request_lifecycle.mjs](../tests/ui_request_lifecycle.mjs) now models a getter-only `dataset` property, so the regression is detected in JavaScript tests. Real browser verification confirmed initial rendering, all four workflows, language switching, repeated requests, reload and no uncaught page/console errors.

## Responsive localization and layout polish

### Symptom

Long tab labels could overlap or overflow, and option/result labels were not fully localized between English and Russian.

### Fix and verification

The visual-only fix in [ui/app.css](../ui/app.css) uses four columns only when width permits, two columns at intermediate widths, and a balanced metric grid. [ui/app.js](../ui/app.js) localizes option labels while preserving backend values and applies locale-aware currency/number formatting. Browser checks at CSS widths 390, 768, 1024 and 1440 pixels found no horizontal overflow.

These fixes did not modify ML/NLP models, RAG corpus, retrieval/generation configuration, evaluation evidence or dependencies.
