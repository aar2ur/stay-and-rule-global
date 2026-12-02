import pytest
import joblib
import numpy as np
from types import SimpleNamespace
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from nlp.sentiment import SentimentModel, SentimentModelError, clean_review, predict_sentiment, load_sentiment_model


@pytest.fixture
def fitted_model():
    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", LogisticRegression(random_state=42))])
    pipeline.fit(
        ["excellent clean friendly hotel", "wonderful clean friendly room", "average ordinary hotel room",
         "ordinary average basic stay", "terrible dirty rude hotel", "awful dirty rude room"],
        ["positive", "positive", "neutral", "neutral", "negative", "negative"],
    )
    return SentimentModel(pipeline, 0.5)


def test_successful_classification_and_export_loading_contract(fitted_model, tmp_path):
    path = tmp_path / "sentiment.joblib"
    joblib.dump(fitted_model, path)
    restored = load_sentiment_model(path)
    assert restored.confidence_threshold == 0.5
    review = "excellent clean friendly hotel"
    result = predict_sentiment(review, model=restored)
    assert result["status"] == "ok"
    assert result["label"] == "positive"
    np.testing.assert_array_equal(restored.pipeline.predict([review]), fitted_model.pipeline.predict([review]))
    np.testing.assert_allclose(restored.pipeline.predict_proba([review]), fitted_model.pipeline.predict_proba([review]))


@pytest.mark.parametrize("score,status", [(0.499999, "uncertain"), (0.5, "ok"), (0.500001, "ok")])
def test_class_mapping_uses_classifier_order_and_threshold_boundary(score, status):
    # Deliberately permuted classes: the largest column must map to neutral.
    classifier = SimpleNamespace(classes_=np.array(["positive", "negative", "neutral"]),
                                 predict_proba=lambda features: np.array([[(1-score)/2, (1-score)/2, score]]))
    vectorizer = SimpleNamespace(transform=lambda texts: csr_matrix([[1, 1]]))
    model = SentimentModel(SimpleNamespace(named_steps={"tfidf": vectorizer, "classifier": classifier}), 0.5)
    result = predict_sentiment("hotel room", model=model)
    assert result["status"] == status
    assert result["label"] == ("neutral" if status == "ok" else None)
    assert result["confidence"] == score


@pytest.mark.parametrize("payload", [b"not a pickle", b"", b"\x80\x04"])
def test_corrupted_artifact_is_reported(payload, tmp_path):
    path = tmp_path / "broken.joblib"
    path.write_bytes(payload)
    with pytest.raises(SentimentModelError):
        load_sentiment_model(path)


def test_missing_artifact(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_sentiment_model(tmp_path / "missing.joblib")


@pytest.mark.parametrize("invalid", [{"pipeline": "wrong"}, SentimentModel(Pipeline([]), 0.5)])
def test_incompatible_artifact_contract(invalid, tmp_path):
    path = tmp_path / "incompatible.joblib"
    joblib.dump(invalid, path)
    with pytest.raises(SentimentModelError):
        load_sentiment_model(path)


def test_artifact_version_mismatch(monkeypatch, tmp_path):
    import warnings
    from sklearn.exceptions import InconsistentVersionWarning
    path = tmp_path / "version.joblib"
    path.touch()
    def incompatible_load(path):
        warnings.warn(InconsistentVersionWarning(estimator_name="LogisticRegression", current_sklearn_version="current", original_sklearn_version="old"))
    monkeypatch.setattr(joblib, "load", incompatible_load)
    with pytest.raises(SentimentModelError):
        load_sentiment_model(path)


@pytest.mark.parametrize("threshold", [float("nan"), -0.1, 1.1])
def test_artifact_rejects_invalid_threshold(threshold, fitted_model, tmp_path):
    path = tmp_path / "invalid-threshold.joblib"
    joblib.dump(SentimentModel(fitted_model.pipeline, threshold), path)
    with pytest.raises(SentimentModelError):
        load_sentiment_model(path)


@pytest.mark.parametrize("text", ["Номер чистый", "Бөлмө таза", "Great room, но грязно"])
def test_cyrillic_language_heuristic(text):
    assert predict_sentiment(text)["status"] == "unsupported_language"


@pytest.mark.parametrize("text", ["Chambre propre et agréable", "Otel temiz ve güzel", "Quarto limpo e agradável", "ห้องพักสะอาด", "房间干净"])
def test_non_cyrillic_languages_are_not_reliably_identified(text, fitted_model):
    # Documents the limitation instead of claiming these inputs are English.
    assert predict_sentiment(text, model=fitted_model)["status"] in {"ok", "uncertain"}


@pytest.mark.parametrize("text", ["quantum neutrino galaxy", "excellent clean friendly election campaign"])
def test_off_topic_text_has_no_topic_guard(text, fitted_model):
    result = predict_sentiment(text, model=fitted_model)
    assert result["status"] == ("uncertain" if text.startswith("quantum") else "ok")


def test_clean_review_removes_contact_patterns_and_invalid_bytes():
    raw = " Great\udce9 Room. test@example.com +1 415 555 0123 https://example.org 12345678 "
    assert clean_review(raw) == "great room."


@pytest.mark.parametrize(
    ("review", "status"),
    [(" \t", "empty"), ("Номер чистый", "unsupported_language"), ("Бөлмө таза", "unsupported_language")],
)
def test_non_inferable_input_is_handled_without_loading_a_model(review, status):
    assert predict_sentiment(review) == {"status": status, "label": None, "confidence": None}


def test_insufficient_and_low_confidence_text_do_not_receive_a_label():
    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", LogisticRegression())])
    pipeline.fit(["friendly staff", "reasonable room", "dirty bed"], ["positive", "neutral", "negative"])
    model = SentimentModel(pipeline=pipeline, confidence_threshold=0.95)

    assert predict_sentiment("unfamiliar", model=model) == {"status": "uncertain", "label": None, "confidence": None}
    prediction = predict_sentiment("friendly staff", model=model)
    assert prediction["status"] == "uncertain"
    assert prediction["label"] is None
    assert 0 < prediction["confidence"] < model.confidence_threshold
