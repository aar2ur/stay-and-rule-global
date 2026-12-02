"""Train and evaluate the review classifier on the pinned Zenodo release."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from nlp.sentiment import (
    CONTACT_PATTERNS,
    INVALID_TEXT_CHARACTERS,
    MIN_MATCHED_FEATURES,
    MODEL_PATH,
    RATING_TO_SENTIMENT,
    SENTIMENT_LABELS,
    SentimentModel,
    clean_review,
    load_sentiment_model,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "b.csv"
SOURCE_MD5 = "606224df7499ae3f6071ccf30bbf0f3a"
RANDOM_SEED = 42
MIN_VALIDATION_ACCURACY = 0.80
MIN_VALIDATION_COVERAGE = 0.20
CONFIDENCE_THRESHOLDS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)


def read_reviews() -> tuple[list[str], list[str], dict]:
    raw = DATA_PATH.read_bytes()
    if hashlib.md5(raw).hexdigest() != SOURCE_MD5:
        raise ValueError("Expected the unmodified b.csv from Zenodo record 1219899.")

    reader = csv.DictReader(StringIO(raw.decode("utf-8", errors="surrogateescape"), newline=""), strict=True)
    if reader.fieldnames != ["S.No.", "Review", "Rating"]:
        raise ValueError("Unexpected columns in the Zenodo CSV.")

    rows_seen = 0
    rows_with_invalid_bytes = 0
    empty_after_cleaning = 0
    contact_counts = Counter({name: 0 for name in CONTACT_PATTERNS})
    review_labels = defaultdict(set)
    for row in reader:
        rows_seen += 1
        text = row["Review"]
        rows_with_invalid_bytes += bool(INVALID_TEXT_CHARACTERS.search(text))
        for name, pattern in CONTACT_PATTERNS.items():
            contact_counts[name] += bool(pattern.search(text))

        cleaned = clean_review(text)
        if not cleaned:
            empty_after_cleaning += 1
            continue
        review_labels[cleaned].add(RATING_TO_SENTIMENT[row["Rating"]])

    consistent_reviews = [(text, next(iter(labels))) for text, labels in review_labels.items() if len(labels) == 1]
    texts, labels = zip(*consistent_reviews, strict=True)
    return list(texts), list(labels), {
        "raw_rows": rows_seen,
        "rows_with_invalid_bytes": rows_with_invalid_bytes,
        "possible_contact_matches_by_pattern": dict(contact_counts),
        "empty_after_cleaning": empty_after_cleaning,
        "duplicates_removed": rows_seen - empty_after_cleaning - len(review_labels),
        "unique_texts_with_conflicting_labels": len(review_labels) - len(consistent_reviews),
        "retained_rows": len(consistent_reviews),
        "retained_label_counts": dict(Counter(labels)),
    }


def prediction_scores(pipeline: Pipeline, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features = pipeline.named_steps["tfidf"].transform(texts)
    classifier = pipeline.named_steps["classifier"]
    scores = classifier.predict_proba(features)
    best_indices = scores.argmax(axis=1)
    return classifier.classes_[best_indices], scores.max(axis=1), features.getnnz(axis=1) >= MIN_MATCHED_FEATURES


def selective_metrics(labels: list[str], predictions: np.ndarray, accepted: np.ndarray) -> dict:
    accepted_count = int(accepted.sum())
    return {
        "coverage": float(accepted.mean()),
        "accepted_count": accepted_count,
        "accuracy_on_accepted": float((predictions[accepted] == np.asarray(labels)[accepted]).mean())
        if accepted_count else 0.0,
    }


def main() -> None:
    texts, labels, preparation = read_reviews()
    development_texts, test_texts, development_labels, test_labels = train_test_split(
        texts, labels, test_size=0.20, stratify=labels, random_state=RANDOM_SEED
    )
    train_texts, validation_texts, train_labels, validation_labels = train_test_split(
        development_texts, development_labels, test_size=0.20,
        stratify=development_labels, random_state=RANDOM_SEED,
    )

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(np.zeros((len(train_labels), 1)), train_labels)
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)),
        ("classifier", LogisticRegression(class_weight="balanced", max_iter=500, random_state=RANDOM_SEED)),
    ])
    pipeline.fit(train_texts, train_labels)

    val_predictions, val_scores, val_has_features = prediction_scores(pipeline, validation_texts)
    for threshold in CONFIDENCE_THRESHOLDS:
        validation = selective_metrics(validation_labels, val_predictions, val_has_features & (val_scores >= threshold))
        if validation["accuracy_on_accepted"] >= MIN_VALIDATION_ACCURACY and validation["coverage"] >= MIN_VALIDATION_COVERAGE:
            break
    else:
        raise RuntimeError("No confidence threshold met both validation targets.")

    test_predictions, test_scores, test_has_features = prediction_scores(pipeline, test_texts)
    baseline_predictions = baseline.predict(np.zeros((len(test_labels), 1)))
    baseline_report = classification_report(
        test_labels, baseline_predictions, labels=SENTIMENT_LABELS, output_dict=True, zero_division=0
    )
    classifier_report = classification_report(
        test_labels, test_predictions, labels=SENTIMENT_LABELS, output_dict=True, zero_division=0
    )
    if classifier_report["macro avg"]["f1-score"] <= baseline_report["macro avg"]["f1-score"]:
        raise RuntimeError("The classifier did not beat the baseline on test macro-F1.")

    model = SentimentModel(pipeline=pipeline, confidence_threshold=threshold)
    with NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".joblib", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(model, temporary_path)
        restored = load_sentiment_model(temporary_path)
        np.testing.assert_array_equal(restored.pipeline.predict(test_texts[:10]), test_predictions[:10])
        temporary_path.replace(MODEL_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(json.dumps({
        "preparation": preparation,
        "random_seed": RANDOM_SEED,
        "split_counts": {"train": len(train_labels), "validation": len(validation_labels), "test": len(test_labels)},
        "baseline_test": baseline_report,
        "classifier_test": classifier_report,
        "decision_threshold": threshold,
        "threshold_validation": validation,
        "threshold_test": selective_metrics(test_labels, test_predictions, test_has_features & (test_scores >= threshold)),
        "artifact": MODEL_PATH.name,
    }, indent=2))


if __name__ == "__main__":
    main()
