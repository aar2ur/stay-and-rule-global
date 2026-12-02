"""Verify the preserved real execution without training or unpickling models."""

import hashlib
import json

import pytest

from tools.inspect_nlp_colab_evidence import ROOT, verify_matrix_report


def test_executed_notebook_is_preserved_byte_for_byte():
    evidence = json.loads((ROOT / "reports/nlp_colab/verification.json").read_text())
    path = ROOT / "notebooks/nlp_experiments_colab_executed.ipynb"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == evidence["inputs"]["executed_notebook"]["sha256"]
    assert evidence["executed_code_cells"] == 18 and evidence["execution_errors"] == 0
    assert evidence["source_differences"] == [{"cell_index_zero_based": 34, "change": "download_results False -> True; export UI only"}]


def test_extracted_evidence_matches_original_member_checksums():
    evidence = json.loads((ROOT / "reports/nlp_colab/verification.json").read_text())
    for name, item in evidence["member_manifest"].items():
        if name.startswith("results/"):
            payload = (ROOT / "reports/nlp_colab" / name.split("/")[-1]).read_bytes()
            assert len(payload) == item["bytes"]
            assert hashlib.sha256(payload).hexdigest() == item["sha256"]


def test_colab_metrics_and_binary_reproducibility_are_distinct():
    evidence = json.loads((ROOT / "reports/nlp_colab/verification.json").read_text())
    assert evidence["exact_metric_reproducibility"]
    assert not evidence["binary_reproducibility"]["identical_to_original_local"]
    assert not evidence["binary_reproducibility"]["model_deserialized_during_audit"]
    assert all(item["delta"] == 0 for item in evidence["comparison_to_local"].values())


def test_confusion_matrix_arithmetic_detects_inconsistent_metrics():
    run = json.loads((ROOT / "reports/nlp_colab/nlp_runtime_report.json").read_text())
    local = json.loads((ROOT / "reports/nlp_experiment.json").read_text())
    evaluation = run["evaluation"]["test"]
    verify_matrix_report(evaluation["confusion_matrix"], evaluation["classification_report"], local["class_order"])
    invalid = json.loads(json.dumps(evaluation["classification_report"]))
    invalid["neutral"]["recall"] = 1
    with pytest.raises(AssertionError):
        verify_matrix_report(evaluation["confusion_matrix"], invalid, local["class_order"])
