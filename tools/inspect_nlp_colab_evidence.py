"""Inspect downloaded Colab evidence without executing notebooks or loading pickle."""

import ast
import base64
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from zipfile import ZipFile

import nbformat

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "reports/nlp_colab"
TEXT_MEMBERS = (
    "results/nlp_runtime_report.json", "results/environment.json", "results/requirements-runtime.txt",
    "results/training.stdout.txt", "results/training.stderr.txt", "results/zenodo_record.json",
    "results/artifact.sha256",
)
FIGURE_MEMBERS = ("results/class_distribution.png", "results/confusion_matrix.png")
SOURCE_MEMBERS = ("nlp/sentiment.py", "nlp/train_sentiment.py", "requirements-nlp-colab.txt",
                  "reports/dataset_cards/tripadvisor_hotel_reviews.md")
SECRET_PATTERNS = {
    "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    "github_token": r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
    "openai_key": r"\bsk-(?:proj-)?[A-Za-z0-9_-]{30,}",
    "aws_key": r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "bearer_secret": r"Bearer\s+[A-Za-z0-9._-]{20,}",
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
    "windows_user_path": r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"<>]+",
    "drive_path": r"/content/drive/|/MyDrive/",
    "credential_assignment": r'''(?i)(?:api_key|access_token|password|client_secret)\s*[=:]\s*["'][^"'\n]{8,}["']''',
}


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def source(cell):
    return "".join(cell["source"])


def stream(cell):
    return "".join("".join(output.get("text", [])) for output in cell.get("outputs", []) if output["output_type"] == "stream")


class Table(HTMLParser):
    def __init__(self, markup):
        super().__init__()
        self.rows, self.row, self.value = [], None, None
        self.feed(markup)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag in {"td", "th"}:
            self.value = ""

    def handle_data(self, value):
        if self.value is not None:
            self.value += value

    def handle_endtag(self, tag):
        if tag in {"td", "th"} and self.value is not None:
            self.row.append(self.value)
            self.value = None
        if tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def tables(cell):
    return [Table("".join(output["data"]["text/html"])).rows for output in cell.get("outputs", [])
            if "text/html" in output.get("data", {})]


def verify_matrix_report(matrix, report, labels):
    total = sum(map(sum, matrix))
    for index, label in enumerate(labels):
        correct = matrix[index][index]
        support = sum(matrix[index])
        predicted = sum(row[index] for row in matrix)
        precision = correct / predicted if predicted else 0
        recall = correct / support if support else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        for metric, actual in [("precision", precision), ("recall", recall), ("f1-score", f1), ("support", support)]:
            assert math.isclose(report[label][metric], actual, rel_tol=0, abs_tol=1e-14)
    assert report["accuracy"] == sum(matrix[i][i] for i in range(len(labels))) / total
    assert math.isclose(report["macro avg"]["f1-score"], sum(report[label]["f1-score"] for label in labels) / len(labels), abs_tol=1e-14)


def inspect():
    clean_path = ROOT / "notebooks/nlp_experiments_colab.ipynb"
    executed_path = ROOT / "notebooks/nlp_experiments_colab_executed.ipynb"
    zip_path = ROOT / "notebooks/nlp_colab_results.zip"
    clean_raw, executed_raw, zip_raw = clean_path.read_bytes(), executed_path.read_bytes(), zip_path.read_bytes()
    clean, executed = json.loads(clean_raw), json.loads(executed_raw)
    nbformat.validate(nbformat.from_dict(clean))
    nbformat.validate(nbformat.from_dict(executed))
    assert len(clean["cells"]) == len(executed["cells"]) == 36
    differences, counts = [], []
    for index, (a, b) in enumerate(zip(clean["cells"], executed["cells"])):
        assert a["cell_type"] == b["cell_type"]
        if source(a) != source(b):
            assert index == 34
            assert source(a).replace("download_results = False", "download_results = True", 1) == source(b)
            differences.append({"cell_index_zero_based": index, "change": "download_results False -> True; export UI only"})
        if b["cell_type"] == "code":
            ast.parse(source(b))
            assert isinstance(b["execution_count"], int) and b["outputs"]
            assert not any(output["output_type"] == "error" for output in b["outputs"])
            counts.append(b["execution_count"])
    assert len(counts) == 18 and counts == sorted(counts)
    local = json.loads((ROOT / "reports/nlp_experiment.json").read_text(encoding="utf-8"))
    protected = {name: digest((ROOT / "models" / name).read_bytes()) for name in ["stay_rule_sentiment.joblib", "stay_rule_global_xgboost.joblib"]}
    assert protected["stay_rule_sentiment.joblib"] == local["artifact"]["sha256"]
    assert protected["stay_rule_global_xgboost.joblib"] == local["frozen_ml_artifact"]["sha256"]
    with ZipFile(zip_path) as archive:
        names = archive.namelist()
        assert len(names) == len(set(names))
        assert set(names) == set(TEXT_MEMBERS + FIGURE_MEMBERS + SOURCE_MEMBERS) | {"models/stay_rule_sentiment.joblib"}
        assert sum(item.file_size for item in archive.infolist()) < 10_000_000
        assert archive.testzip() is None
        payloads = {name: archive.read(name) for name in names}

    run = json.loads(payloads["results/nlp_runtime_report.json"])
    training = run["training"]
    assert training == json.loads(payloads["results/training.stdout.txt"])
    assert payloads["results/training.stderr.txt"] == b""
    assert run["runtime_kind"] == "google.colab" and run["environment"]["platform"].startswith("Linux")
    assert json.loads(payloads["results/environment.json"]) == run["environment"]
    freeze = dict(line.split("==") for line in payloads["results/requirements-runtime.txt"].decode().splitlines() if line)
    assert freeze == run["environment"]["all_packages"]
    assert all(local["environment"]["packages"][name] == value for name, value in run["environment"]["core_packages"].items())
    assert run["dataset"]["md5"] == local["dataset"]["md5"]
    assert run["dataset"]["sha256"] == local["dataset"]["sha256"]
    assert run["dataset"]["bytes"] == local["dataset"]["bytes"]
    assert run["dataset"]["api_metadata_checked_this_run"] and run["dataset"]["acquisition"] == "zenodo_download"
    zenodo = json.loads(payloads["results/zenodo_record.json"])
    assert zenodo["id"] == 1219899 and zenodo["metadata"]["license"]["id"] == "cc-by-nc-4.0"
    data_info = next(item for item in zenodo["files"] if item["key"] == "b.csv")
    assert data_info["checksum"] == "md5:" + run["dataset"]["md5"] and data_info["size"] == run["dataset"]["bytes"]
    raw_local = ROOT / "data/raw/b.csv"
    if raw_local.is_file():
        assert digest(raw_local.read_bytes()) == run["dataset"]["sha256"]
    assert run["split"]["counts"] == training["split_counts"] == local["split_counts"]
    assert run["split"]["class_counts"] == local["split_class_counts"]
    assert run["split"]["cleaned_text_overlap"] == 0 and run["split"]["seed"] == 42
    assert training["preparation"] == local["preparation"]
    assert run["evaluation"]["hyperparameters"] == local["hyperparameters"]
    for split in ["validation", "test"]:
        evaluation = run["evaluation"][split]
        verify_matrix_report(evaluation["confusion_matrix"], evaluation["classification_report"], local["class_order"])
        assert evaluation["classification_report"] == local["evaluation"][split]["classification_report"]
        assert evaluation["selective"] == local["evaluation"][split]["selective"]
        assert evaluation["selective_by_true_class"] == local["evaluation"][split]["selective_by_true_class"]
        selected = evaluation["selective_by_true_class"]
        accepted = sum(item["accepted_count"] for item in selected.values())
        correct = sum(item["correct_accepted"] for item in selected.values())
        assert accepted == evaluation["selective"]["accepted_count"]
        assert correct / accepted == evaluation["selective"]["accuracy_on_accepted"]
        for item in selected.values():
            assert item["coverage"] == item["accepted_count"] / item["support"]
            assert item["accuracy_on_accepted_true_class"] == item["correct_accepted"] / item["accepted_count"]
    assert training["baseline_test"] == local["baseline"]["test"]
    assert training["classifier_test"] == run["evaluation"]["test"]["classification_report"]
    assert training["threshold_test"] == run["evaluation"]["test"]["selective"]
    assert training["threshold_validation"] == run["evaluation"]["validation"]["selective"]
    assert training["decision_threshold"] == local["confidence"]["threshold"] == 0.5
    for name, value in run["comparison_to_local"].items():
        assert value["local"] == value["this_run"] and value["delta"] == 0
    model_hash = digest(payloads["models/stay_rule_sentiment.joblib"])
    assert model_hash == run["artifact"]["sha256"] == "ad8402d7dd4de623754830f4ac4e33a684445acbcc22939b52329816806084fa"
    assert len(payloads["models/stay_rule_sentiment.joblib"]) == run["artifact"]["bytes"]
    assert payloads["results/artifact.sha256"].decode().strip() == model_hash + "  models/stay_rule_sentiment.joblib"
    for name in SOURCE_MEMBERS:
        assert digest(payloads[name]) == run["source_manifest"][name]
        assert payloads[name] == (ROOT / name).read_bytes()

    cells = executed["cells"]
    assert json.loads(stream(cells[3]).split("\nSetup seconds:", 1)[0]) == run["environment"]["core_packages"]
    assert float(stream(cells[3]).split("Setup seconds:", 1)[1]) == run["timing_seconds"]["setup"]
    assert json.loads(stream(cells[7])) == run["dataset"]
    assert json.loads(stream(cells[11])) == training["preparation"]
    assert json.loads(stream(cells[13])) == run["eda"]
    assert json.loads(stream(cells[17])) == run["split"]
    assert run["source_bundle_sha256"] in stream(cells[1])
    assert str(run["timing_seconds"]["training_evaluation_export"]) in stream(cells[19])
    assert json.loads(stream(cells[19]).split("Baseline: ", 1)[1]) == training["baseline_test"]
    threshold_stream = stream(cells[21])
    assert float(threshold_stream.split("Selected threshold:", 1)[1].splitlines()[0]) == training["decision_threshold"]
    assert json.loads(threshold_stream.split("Validation: ", 1)[1].split("\nLocal threshold:", 1)[0]) == training["threshold_validation"]
    assert float(stream(cells[23]).split("Accuracy: ", 1)[1]) == training["classifier_test"]["accuracy"]
    artifact_output = stream(cells[33]).split("\nResults ZIP:", 1)[0]
    assert json.loads(artifact_output) == run["artifact"]
    expected_report = [[label, *[str(training["classifier_test"][label][key]) for key in ["precision", "recall", "f1-score", "support"]]]
                       for label in ["negative", "neutral", "positive", "macro avg", "weighted avg"]]
    assert tables(cells[23])[0][1:] == expected_report
    assert tables(cells[27])[0][1:] == [[name, *map(str, values.values())] for name, values in run["comparison_to_local"].items()]
    assert tables(cells[27])[1][1:] == [[name, str(report["macro avg"]["f1-score"]), str(report["accuracy"])]
        for name, report in [("Most frequent", training["baseline_test"]), ("TF-IDF + LR", training["classifier_test"])]]
    assert tables(cells[25])[0][1:] == [[str(item[key]) for key in ["threshold", "coverage", "accuracy_on_accepted"]]
        for item in run["evaluation"]["validation_candidates"]]
    assert tables(cells[29])[0][1:] == [[split, *[str(run["evaluation"][split]["selective"][key])
        for key in ["accepted_count", "coverage", "accuracy_on_accepted"]]] for split in ["validation", "test"]]
    assert tables(cells[29])[1][1:] == [
        [split, label, f"{item['accepted_count']} / {item['support']}", str(item["coverage"]),
         str(item["accuracy_on_accepted_true_class"]), str(item["accepted_subset_metrics"]["f1-score"])]
        for split in ["validation", "test"] for label, item in run["evaluation"][split]["selective_by_true_class"].items()]
    markdown = next(output["data"]["text/markdown"] for output in cells[9]["outputs"] if "text/markdown" in output.get("data", {}))
    assert "".join(markdown) == payloads["reports/dataset_cards/tripadvisor_hotel_reviews.md"].decode("utf-8").replace("\r\n", "\n")
    for example in tables(cells[31])[0][1:]:
        _, status, label, confidence = example
        assert status in {"ok", "empty", "unsupported_language", "uncertain"}
        if status == "ok":
            assert label in local["class_order"] and training["decision_threshold"] <= float(confidence) <= 1
        else:
            assert label == "None"
    assert any("nlp_colab_results.zip\", " + str(len(zip_raw)) in "".join(output.get("data", {}).get("application/javascript", []))
               for output in cells[34]["outputs"])
    for index, name in [(15, "results/class_distribution.png"), (25, "results/confusion_matrix.png")]:
        image = next(output["data"]["image/png"] for output in cells[index]["outputs"] if "image/png" in output.get("data", {}))
        assert base64.b64decode("".join(image)) == payloads[name]

    text_files = {"executed_notebook": executed_raw.decode("utf-8")}
    text_files.update({name: payloads[name].decode("utf-8") for name in TEXT_MEMBERS + SOURCE_MEMBERS})
    findings = {pattern: [name for name, text in text_files.items() if re.search(regex, text)] for pattern, regex in SECRET_PATTERNS.items()}
    assert not any(findings.values()), "Sensitive-data patterns require manual review before extraction."
    member_manifest = {name: {"bytes": len(payload), "sha256": digest(payload)} for name, payload in payloads.items()}
    original_source_zip = ROOT / "data/processed/nlp_colab_source.zip"
    source_zip_verified = False
    if original_source_zip.is_file() and digest(original_source_zip.read_bytes()) == run["source_bundle_sha256"]:
        with ZipFile(original_source_zip) as bundle:
            manifest = json.loads(bundle.read("manifest.json"))
            assert manifest == run["source_manifest"]
            assert all(digest(bundle.read(name)) == checksum for name, checksum in manifest.items())
        source_zip_verified = True

    summary = {
        "inspected_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Read-only notebook/ZIP inspection, CRC/SHA-256 and report arithmetic; no training or pickle loading",
        "inputs": {"clean_notebook": {"sha256": digest(clean_raw), "bytes": len(clean_raw)},
                   "executed_notebook": {"sha256": digest(executed_raw), "bytes": len(executed_raw)},
                   "results_zip": {"sha256": digest(zip_raw), "bytes": len(zip_raw)}},
        "cells": 36, "executed_code_cells": 18, "execution_errors": 0, "execution_counts": counts,
        "source_differences": differences, "training_sources_match_local": True,
        "original_source_zip_verified": source_zip_verified, "member_manifest": member_manifest,
        "dataset": run["dataset"], "environment": run["environment"], "timing_seconds": run["timing_seconds"],
        "comparison_to_local": run["comparison_to_local"], "exact_metric_reproducibility": True,
        "binary_reproducibility": {"identical_to_original_local": model_hash == protected["stay_rule_sentiment.joblib"],
                                   "colab_sha256": model_hash, "local_sha256": protected["stay_rule_sentiment.joblib"],
                                   "colab_bytes": run["artifact"]["bytes"], "model_deserialized_during_audit": False},
        "privacy_review": {"pattern_findings": findings,
                           "manual_review": "Outputs contain aggregate metrics, plots, fixed synthetic examples, public dataset attribution and transient Colab widget UUIDs; no account identifiers or raw reviews observed.",
                           "limitations": "Pattern scanning and manual inspection are not a proof that all possible sensitive information is absent; binary model not inspected by deserialization."},
        "protected_local_artifacts": protected,
    }
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name in TEXT_MEMBERS + FIGURE_MEMBERS:
        (DESTINATION / Path(name).name).write_bytes(payloads[name])
    (DESTINATION / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    assert executed_path.read_bytes() == executed_raw and zip_path.read_bytes() == zip_raw
    assert protected == {name: digest((ROOT / "models" / name).read_bytes()) for name in protected}
    return summary


if __name__ == "__main__":
    result = inspect()
    print(json.dumps({key: result[key] for key in ["cells", "executed_code_cells", "execution_errors", "source_differences", "exact_metric_reproducibility", "binary_reproducibility"]}, indent=2))
