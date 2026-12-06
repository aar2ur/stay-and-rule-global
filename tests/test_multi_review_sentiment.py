"""Batch aggregation and input contracts without retraining the estimator."""

from unittest.mock import Mock

import pytest

from nlp import sentiment


@pytest.fixture
def predictor(monkeypatch):
    def classify(review, *, model):
        assert model is loader.return_value
        return ({"status": "uncertain", "label": None, "confidence": 0.4} if review == "uncertain" else
                {"status": "ok", "label": review, "confidence": 0.9})

    loader = Mock()
    predict = Mock(side_effect=classify)
    monkeypatch.setattr(sentiment, "predict_sentiment", predict)
    return loader, predict


@pytest.mark.parametrize("reviews,score,accepted", [
    (["positive"], 100, 1),
    (["positive", "neutral", "negative"], 50, 3),
    (["positive"] * 10, 100, 10),
    (["neutral"] * 10, 50, 10),
    (["negative"] * 10, 0, 10),
    (["positive", "positive", "neutral", "uncertain", "Чистый номер"], 250 / 3, 3),
    (["uncertain", "Чистый номер", "https://example.org"], None, 0),
])
def test_aggregation(reviews, score, accepted, predictor):
    loader, predict = predictor
    result = sentiment.analyze_reviews(reviews, model_loader=loader)
    loader.assert_called_once()
    expected_inferred = [review for review in reviews if not sentiment.review_input_status(review)]
    assert [call.args[0] for call in predict.call_args_list] == expected_inferred
    assert result["total"] == len(reviews)
    assert result["accepted"] == accepted
    assert result["rejected"] == len(reviews) - accepted
    assert result["score"] == score
    assert result["status"] == ("ok" if accepted else "insufficient_evidence")
    for label in sentiment.SENTIMENT_LABELS:
        assert result["counts"][label] == reviews.count(label)
        assert result["percentages"][label] == (100 * reviews.count(label) / accepted if accepted else None)
    assert [item["status"] for item in result["reviews"]] == [
        sentiment.review_input_status(review) or ("uncertain" if review == "uncertain" else "ok") for review in reviews]


@pytest.mark.parametrize("reviews", [[], [" "], ["valid", "\t"], ["valid"] * 11, ["valid", 1], "not a list"])
def test_invalid_batch_rejected_before_loading(reviews):
    loader = Mock()
    with pytest.raises(sentiment.InvalidReviewBatch):
        sentiment.analyze_reviews(reviews, model_loader=loader)
    loader.assert_not_called()


def test_all_non_inferable_reviews_skip_model():
    loader = Mock()
    result = sentiment.analyze_reviews(["Отель", "https://example.org"], model_loader=loader)
    assert result["score"] is None
    assert [item["status"] for item in result["reviews"]] == ["unsupported_language", "empty"]
    loader.assert_not_called()


@pytest.mark.skipif(not sentiment.MODEL_PATH.is_file(), reason="local sentiment artifact not provisioned")
def test_real_model_single_and_batch_inference_match():
    model = sentiment.load_sentiment_model()
    reviews = ["The room was beautiful and the staff were wonderful and friendly.",
               "The room was dirty and the staff were rude. A terrible experience.", "Чистый номер"]
    batch = sentiment.analyze_reviews(reviews, model_loader=lambda: model)
    assert batch["reviews"] == [sentiment.predict_sentiment(review, model=model) for review in reviews]
    assert batch["accepted"] >= 1


def test_streamlit_dispatch_preserves_legacy_and_rejects_duplicate_events(monkeypatch):
    import app

    state = type("State", (dict,), {})()
    state.ui_results = {}
    state[app.COMPONENT_KEY] = {}
    monkeypatch.setattr(app.st, "session_state", state)
    batch = Mock(return_value={"score": 50})
    legacy = Mock(return_value={"status": "ok"})
    monkeypatch.setattr(app, "review_batch_result", batch)
    monkeypatch.setattr(app, "review_result", legacy)

    event = {"id": "batch", "kind": "review", "fields": {"reviews": ["a", "b"]}}
    state[app.COMPONENT_KEY]["submit"] = event
    app.handle_submit()
    app.handle_submit()
    batch.assert_called_once_with(event["fields"])
    assert state.ui_results["review"] == {"request_id": "batch", "score": 50}

    state[app.COMPONENT_KEY]["submit"] = {"id": "single", "kind": "review", "fields": {"review": "a"}}
    app.handle_submit()
    legacy.assert_called_once_with({"review": "a"})
    assert state.ui_results["review"] == {"request_id": "single", "status": "ok"}
