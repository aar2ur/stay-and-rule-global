import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from nlp.sentiment import SentimentModel, clean_review, predict_sentiment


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
