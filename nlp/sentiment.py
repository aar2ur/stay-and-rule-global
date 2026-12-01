"""Review text preparation and local sentiment inference."""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import joblib
from sklearn.pipeline import Pipeline

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "stay_rule_sentiment.joblib"
SENTIMENT_LABELS = ("negative", "neutral", "positive")
RATING_TO_SENTIMENT = {
    "1": "negative",
    "2": "negative",
    "3": "neutral",
    "4": "positive",
    "5": "positive",
}
MIN_MATCHED_FEATURES = 2

CONTACT_PATTERNS = {
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE | re.ASCII),
    "phone": re.compile(
        r"(?<!\w)(?:\+[0-9]{1,3}[ .-]+)?"
        r"(?:\([0-9]{2,4}\)[ .-]*|[0-9]{2,4}[ .-]+)"
        r"[0-9]{3,4}[ .-]+[0-9]{3,4}(?!\w)"
    ),
    "web_address": re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE),
    "long_number": re.compile(r"\b[0-9]{5,}\b"),
}
INVALID_TEXT_CHARACTERS = re.compile(r"[\udc80-\udcff\ufffd]")
CYRILLIC_CHARACTERS = re.compile(r"[\u0400-\u052f]")


@dataclass(frozen=True)
class SentimentModel:
    pipeline: Pipeline
    confidence_threshold: float


class SentimentPrediction(TypedDict):
    status: Literal["ok", "empty", "uncertain", "unsupported_language"]
    label: str | None
    confidence: float | None


def clean_review(review: str) -> str:
    """Normalize text and remove byte artifacts and likely contact details."""
    text = unicodedata.normalize("NFKC", INVALID_TEXT_CHARACTERS.sub(" ", review))
    for pattern in CONTACT_PATTERNS.values():
        text = pattern.sub(" ", text)
    return " ".join(text.casefold().split())


def load_sentiment_model(path: Path = MODEL_PATH) -> SentimentModel:
    if not path.is_file():
        raise FileNotFoundError(f"Missing sentiment model: {path}. Run python -m nlp.train_sentiment.")
    return joblib.load(path)


def predict_sentiment(review: str, *, model: SentimentModel | None = None) -> SentimentPrediction:
    text = clean_review(review)
    if not text:
        return {"status": "empty", "label": None, "confidence": None}
    if CYRILLIC_CHARACTERS.search(text):
        return {"status": "unsupported_language", "label": None, "confidence": None}

    fitted = model if model is not None else load_sentiment_model()
    features = fitted.pipeline.named_steps["tfidf"].transform([text])
    if features.getnnz() < MIN_MATCHED_FEATURES:
        return {"status": "uncertain", "label": None, "confidence": None}

    classifier = fitted.pipeline.named_steps["classifier"]
    scores = classifier.predict_proba(features)[0]
    best_index = int(scores.argmax())
    confidence = float(scores[best_index])
    if confidence < fitted.confidence_threshold:
        return {"status": "uncertain", "label": None, "confidence": confidence}
    return {"status": "ok", "label": str(classifier.classes_[best_index]), "confidence": confidence}
