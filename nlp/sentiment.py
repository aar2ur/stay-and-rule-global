"""Review text preparation and local sentiment inference."""

import re
import unicodedata
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import joblib
import numpy as np
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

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
MAX_REVIEWS = 10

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
    """Load a trusted local joblib only; validation does not sandbox pickle code."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing sentiment model: {path}. Run python -m nlp.train_sentiment.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(path)
        if not isinstance(model, SentimentModel) or not isinstance(model.pipeline, Pipeline):
            raise ValueError("Expected a SentimentModel containing a Pipeline.")
        vectorizer = model.pipeline.named_steps["tfidf"]
        classifier = model.pipeline.named_steps["classifier"]
        if not isinstance(vectorizer, TfidfVectorizer) or not isinstance(classifier, LogisticRegression):
            raise ValueError("Unexpected sentiment pipeline steps.")
        check_is_fitted(vectorizer)
        check_is_fitted(classifier)
        if set(classifier.classes_) != set(SENTIMENT_LABELS):
            raise ValueError("Unexpected sentiment classes.")
        if not np.isfinite(model.confidence_threshold) or not 0 <= model.confidence_threshold <= 1:
            raise ValueError("Invalid confidence threshold.")
        # Exercise the fitted feature/classifier contract without user input.
        probabilities = model.pipeline.predict_proba(["hotel room"])
        if (probabilities.shape != (1, 3) or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1)):
            raise ValueError("Invalid sentiment probabilities.")
        return model
    except Exception as error:
        raise SentimentModelError("Cannot load a compatible sentiment artifact.") from error


class SentimentModelError(RuntimeError):
    """A trusted artifact is corrupt, incompatible, or violates the model contract."""


class InvalidReviewBatch(ValueError):
    """The submitted list is empty, too large, or contains a blank entry."""


def review_input_status(review: str) -> Literal["empty", "unsupported_language"] | None:
    """Check text without loading a model; Cyrillic is only a language heuristic."""
    text = clean_review(review)
    if not text:
        return "empty"
    if CYRILLIC_CHARACTERS.search(text):
        return "unsupported_language"
    return None


def predict_sentiment(review: str, *, model: SentimentModel | None = None) -> SentimentPrediction:
    status = review_input_status(review)
    if status:
        return {"status": status, "label": None, "confidence": None}
    text = clean_review(review)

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


def analyze_reviews(reviews, *, model_loader=load_sentiment_model):
    """Classify separately; aggregate only reviews accepted by the frozen model."""
    if (not isinstance(reviews, list) or not 1 <= len(reviews) <= MAX_REVIEWS
            or any(not isinstance(review, str) or not review.strip() for review in reviews)):
        raise InvalidReviewBatch("Expected 1–10 nonblank review texts.")

    model = None
    results = []
    counts = dict.fromkeys(SENTIMENT_LABELS, 0)
    for review in reviews:
        status = review_input_status(review)
        if status:
            prediction = {"status": status, "label": None, "confidence": None}
        else:
            if model is None:
                model = model_loader()
            prediction = predict_sentiment(review, model=model)
        if prediction["status"] == "ok":
            counts[prediction["label"]] += 1
        results.append(prediction)

    accepted = sum(counts.values())
    return {
        "status": "ok" if accepted else "insufficient_evidence",
        "total": len(results),
        "accepted": accepted,
        "rejected": len(results) - accepted,
        "counts": counts,
        "percentages": {label: 100 * count / accepted if accepted else None for label, count in counts.items()},
        "score": (100 * counts["positive"] + 50 * counts["neutral"]) / accepted if accepted else None,
        "reviews": results,
    }
