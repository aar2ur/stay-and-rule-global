"""Audit the existing trusted artifact without fitting or tuning any model."""

import hashlib
import importlib.metadata
import json
import platform
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from nlp.sentiment import MODEL_PATH, SENTIMENT_LABELS, load_sentiment_model
from nlp.train_sentiment import (
    CONFIDENCE_THRESHOLDS, DATA_PATH, MIN_VALIDATION_ACCURACY,
    MIN_VALIDATION_COVERAGE, RANDOM_SEED, prediction_scores, read_reviews,
    selective_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "nlp_experiment.json"


def file_evidence(path: Path) -> dict:
    raw = path.read_bytes()
    return {
        "path": path.relative_to(ROOT).as_posix(), "bytes": len(raw),
        "md5": hashlib.md5(raw).hexdigest(), "sha256": hashlib.sha256(raw).hexdigest(),
    }


def evaluate() -> dict:
    started = time.perf_counter()
    texts, labels, preparation = read_reviews()
    dev_x, test_x, dev_y, test_y = train_test_split(
        texts, labels, test_size=0.20, stratify=labels, random_state=RANDOM_SEED,
    )
    train_x, val_x, train_y, val_y = train_test_split(
        dev_x, dev_y, test_size=0.20, stratify=dev_y, random_state=RANDOM_SEED,
    )
    assert not (set(train_x) & set(val_x) or set(train_x) & set(test_x) or set(val_x) & set(test_x))
    model = load_sentiment_model()
    assert model.confidence_threshold == 0.50, "Audit must not retune the threshold."
    splits = {}
    for name, x, y in [("validation", val_x, val_y), ("test", test_x, test_y)]:
        predictions, scores, has_features = prediction_scores(model.pipeline, x)
        accepted = has_features & (scores >= model.confidence_threshold)
        truth = np.asarray(y)
        accepted_report = classification_report(
            truth[accepted], predictions[accepted], labels=SENTIMENT_LABELS,
            output_dict=True, zero_division=0,
        )
        per_class = {}
        for label in SENTIMENT_LABELS:
            mask = truth == label
            class_accepted = mask & accepted
            count = int(class_accepted.sum())
            correct = int((predictions[class_accepted] == label).sum())
            per_class[label] = {
                "support": int(mask.sum()), "accepted_count": count,
                "correct_accepted": correct, "coverage": float(accepted[mask].mean()),
                "accuracy_on_accepted_true_class": correct / count if count else None,
                "accepted_subset_metrics": accepted_report[label],
            }
        splits[name] = {
            "classification_report": classification_report(
                y, predictions, labels=SENTIMENT_LABELS, output_dict=True, zero_division=0,
            ),
            "selective": selective_metrics(y, predictions, accepted),
            "selective_by_true_class": per_class,
            "accepted_classification_report": accepted_report,
            "confusion_matrix": confusion_matrix(y, predictions, labels=SENTIMENT_LABELS).tolist(),
        }
    majority = Counter(train_y).most_common(1)[0][0]
    baseline = classification_report(
        test_y, [majority] * len(test_y), labels=SENTIMENT_LABELS, output_dict=True, zero_division=0,
    )
    classifier = model.pipeline.named_steps["classifier"]
    vectorizer = model.pipeline.named_steps["tfidf"]
    tfidf_parameters = vectorizer.get_params(deep=False)
    tfidf_parameters["dtype"] = f"{vectorizer.dtype.__module__}.{vectorizer.dtype.__qualname__}"
    result = {
        "schema_version": 1, "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Reload independently trained local artifact; reconstruct original splits; no refit or retuning",
        "dataset": {**file_evidence(DATA_PATH), "source": "https://zenodo.org/records/1219899",
                    "download": "https://zenodo.org/api/records/1219899/files/b.csv/content",
                    "release": "v1 (repository documentation)", "license": "CC-BY-NC-4.0",
                    "published_md5_verified_before_processing": True},
        "preparation": preparation, "seed": RANDOM_SEED,
        "split_protocol": "stratified 80/20 development/test; stratified 80/20 train/validation within development; seed 42 for both",
        "split_counts": {"train": len(train_y), "validation": len(val_y), "test": len(test_y)},
        "split_class_counts": {name: dict(Counter(y)) for name, y in [("train", train_y), ("validation", val_y), ("test", test_y)]},
        "cleaned_text_split_overlap": 0, "class_order": list(SENTIMENT_LABELS),
        "baseline": {"strategy": "most_frequent", "test": baseline},
        "hyperparameters": {"tfidf": tfidf_parameters, "classifier": classifier.get_params(deep=False)},
        "vocabulary_size": len(vectorizer.vocabulary_), "solver_iterations": classifier.n_iter_.tolist(),
        "confidence": {"threshold": model.confidence_threshold, "min_matched_features": 2,
                       "validation_candidates": list(CONFIDENCE_THRESHOLDS),
                       "min_validation_accuracy": MIN_VALIDATION_ACCURACY,
                       "min_validation_coverage": MIN_VALIDATION_COVERAGE,
                       "selection": "first qualifying candidate, preserved from original training"},
        "evaluation": splits, "artifact": file_evidence(MODEL_PATH),
        "frozen_ml_artifact": file_evidence(ROOT / "models" / "stay_rule_global_xgboost.joblib"),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "packages": dict(sorted((dist.metadata['Name'], dist.version) for dist in importlib.metadata.distributions()))},
        "timing_seconds": {
            "original_download": 18.5759992, "original_training_evaluation_export": 17.118412,
            "original_independent_audit": 17.780665400001453,
            "original_timing_source": "Phase 1 terminal outputs preserved in the review conversation; not remeasured here",
            "original_fit_only": None,
        },
        "limitations": ["Cyrillic detection is not general language identification or English validation.",
                        "No topic detector; off-topic text can receive confident sentiment.",
                        "Weak neutral-class performance; ratings are proxy sentiment labels.",
                        "Confidence scores are not independently calibrated probabilities.",
                        "Random review split does not establish hotel, country or temporal generalization."],
    }
    result["timing_seconds"]["artifact_reevaluation"] = time.perf_counter() - started
    return result


if __name__ == "__main__":
    report = evaluate()
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(f"Saved {REPORT_PATH}")
