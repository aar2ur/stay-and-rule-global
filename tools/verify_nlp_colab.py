"""Check notebook structure and optionally run every code cell locally, offline."""

import argparse
import ast
import contextlib
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import nbformat

# Support both python tools/verify_nlp_colab.py and module invocation.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_nlp_colab import prepare_bundle


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(execute=False):
    notebook_path = ROOT / "notebooks/nlp_experiments_colab.ipynb"
    notebook = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(notebook)
    code_cells = [(index, cell) for index, cell in enumerate(notebook.cells) if cell.cell_type == "code"]
    for index, cell in code_cells:
        ast.parse(cell.source, filename=f"cell-{index}")
        assert cell.execution_count is None and cell.outputs == []
    report = {"verified_at_utc": datetime.now(timezone.utc).isoformat(),
              "notebook_sha256": sha256(notebook_path), "cells": len(notebook.cells),
              "code_cells": len(code_cells), "schema_and_syntax_valid": True,
              "hosted_colab_executed": False, "local_sequential_execution": False}
    if not execute:
        return report

    protected = [ROOT / "models/stay_rule_sentiment.joblib", ROOT / "models/stay_rule_global_xgboost.joblib"]
    before = {path.name: sha256(path) for path in protected}
    scratch = ROOT / "data/processed"
    bundle = scratch / "nlp_colab_source.zip"
    prepare_bundle(bundle)
    overrides = {"STAY_RULE_NLP_BUNDLE": str(bundle), "STAY_RULE_NLP_PYTHON": sys.executable,
                 "STAY_RULE_NLP_DATASET": str(ROOT / "data/raw/b.csv"), "STAY_RULE_NLP_WORK_PARENT": str(scratch)}
    previous = {key: os.environ.get(key) for key in overrides}
    namespace = {}
    started = time.perf_counter()
    try:
        os.environ.update(overrides)
        with (scratch / "nlp_notebook_local_execution.log").open("w", encoding="utf-8") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                for index, cell in code_cells:
                    print(f"Executing cell {index}", flush=True)
                    exec(compile(cell.source, f"nlp_colab_cell_{index}", "exec"), namespace)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        assert before == {path.name: sha256(path) for path in protected}, "Protected local model changed."

    run = namespace["run_report"]
    report.update({"local_sequential_execution": True, "execution_seconds": time.perf_counter() - started,
                   "local_environment": run["environment"], "dataset": run["dataset"],
                   "comparison_to_local": run["comparison_to_local"], "exported_scratch_artifact": run["artifact"],
                   "runtime_timing_seconds": run["timing_seconds"], "source_bundle_sha256": run["source_bundle_sha256"],
                   "source_manifest": run["source_manifest"], "protected_local_artifacts_unchanged": before,
                   "runtime_results": namespace["result_zip"].relative_to(ROOT).as_posix(),
                   "colab_upload_network_and_fresh_venv_not_exercised_locally": True})
    resolutions = {}
    for version in ["312", "313"]:
        path = scratch / f"nlp_colab_linux_cp{version}_resolution.json"
        if path.is_file():
            resolution = json.loads(path.read_text(encoding="utf-8"))
            resolutions[f"cp{version}"] = {
                "method": "pip --dry-run --ignore-installed --only-binary=:all: targeting Linux x86_64",
                "packages": {item["metadata"]["name"]: item["metadata"]["version"] for item in resolution["install"]},
                "report_sha256": sha256(path), "packages_installed": False,
            }
    report["linux_dependency_resolution"] = resolutions
    (ROOT / "reports/nlp_colab_verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Train only inside a copied scratch workspace using the existing venv and CSV")
    result = verify(parser.parse_args().execute)
    print(json.dumps({key: result[key] for key in ["cells", "code_cells", "schema_and_syntax_valid", "local_sequential_execution", "hosted_colab_executed"]}, indent=2))
    if "execution_seconds" in result:
        print("Local execution seconds:", result["execution_seconds"])
