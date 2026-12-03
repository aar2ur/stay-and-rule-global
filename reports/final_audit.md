# Phase 8 — final project audit

## Audit scope

Audited [AGENTS.md](../AGENTS.md), [README.md](../README.md), ML/NLP/RAG/Streamlit source, reports, dataset cards, notebooks, locks, tests, Git ignore rules and historical evaluation evidence on branch `feature/rag`.

## Architecture audit

- **ML:** frozen XGBoost configuration 05 predicts historical Portuguese ADR from pre-booking fields; ICP adjustment is a separate post-processing heuristic.
- **NLP:** TF-IDF + Logistic Regression predicts sentiment from review text with input validation and uncertainty handling.
- **RAG:** official-source corpus → metadata/applicability filter → TF-IDF baseline or multilingual E5-small dense retrieval → NumPy/SQLite index → local LM Studio Qwen3-4B → schema, citation, scope, language and safety validation.
- **UI:** Streamlit v2 custom component with HeroUI vendor CSS, four tabs, cached lazy resources, request IDs, duplicate protection and independent ML/RAG failure paths.

## Integrity results

- Branch: `feature/rag`.
- Frozen retrieval and corpus checksums: 0 mismatches.
- Historical Phase 6 and Phase 6B raw JSON/CSV evidence remains present and unmodified by Phase 8.
- Phase 6B generation configuration remains the application configuration; no tuning or evaluation set changes were made.
- ML model binaries and raw datasets are ignored; no GGUF weights, virtual environment or generated index files are tracked.
- No secrets or `.env` files were found in tracked files. Local `data/raw`, `data/processed`, `models` binaries and `.venv` are ignored.

## Reproducibility audit

| Area | Result |
|---|---|
| Python | Python 3.12.10 selected and recorded. |
| Dependencies | `requirements-app-lock.txt`, `requirements-rag-lock.txt`, `requirements-lock.txt`; `pip check` clean. |
| ML | `ml.export_model`, frozen model card, checksum and notebook instructions present. |
| NLP | training/evaluation modules, checksummed Zenodo input instructions and Colab notebooks present. |
| RAG model | pinned E5 revision and tokenizer provenance recorded; CPU setup documented. |
| RAG index | `python -m rag.cli build --as-of 2026-12-02` rebuild path; Phase 3 report recorded byte-identical rebuild. |
| LLM | exact LM Studio identifier and `lms load` command documented in [README](../README.md). |
| Application | `python -m streamlit run app.py --server.address 127.0.0.1`. |

## Evaluation consolidation

Retrieval and answer quality are separate. Frozen E5 dense retrieval achieved Recall@3 **1.000** and MRR@5 **0.955** on 11 applicable regulatory scenarios; TF-IDF achieved **0.364** and **0.273**. Original Phase 6 exact status match was **12/24**, with 6/11 regulatory answers manually accepted. Phase 6B held-out exact status match was **13/20**. These figures do not claim universal semantic correctness or legal coverage.

## Git readiness

The working tree contains the complete staged-for-review project deliverables as untracked files because no commit was requested. Before a future commit, review the untracked list and add only source, tests, reports, notebooks, cards and locks. Keep ignored raw data, model binaries, GGUF weights, `.venv`, caches, generated indexes and temporary browser files out of Git. No commit, push or merge was performed.

## Final verification

- Full regression: **378 passed, 4 existing warnings**.
- `pip check`: clean.
- `git diff --check`: clean.
- Pylance diagnostics on modified Python files: no errors.
- Protected artifact checks: retrieval/corpus 0 mismatches.

The original assignment slides were not present, so the requirement matrix in [final_compliance_matrix.md](./final_compliance_matrix.md) explicitly marks unverifiable claims instead of inferring compliance.

Phase 8B UI/reliability follow-up is documented in [phase8b_ui_polish.md](./phase8b_ui_polish.md). It preserves frozen evaluation artifacts and records the Russian Kyrgyzstan/USA visa abstention as a generation-validator limitation.
