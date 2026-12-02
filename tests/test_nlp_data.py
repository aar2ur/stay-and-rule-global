"""Preparation contract tests use a synthetic CSV and never download data."""
import hashlib

from sklearn.model_selection import train_test_split

from nlp import train_sentiment as training


def test_deduplication_conflicts_and_split_isolation(tmp_path, monkeypatch):
    rows = ["S.No.,Review,Rating"]
    for i in range(60):
        rows.append(f"{i},Hotel room sample {i},{[1, 3, 5][i % 3]}")
    rows.extend(["60, HOTEL  ROOM sample 0 ,1", "61,conflicting text,1", "62,conflicting text,5", "63,   ,3"])
    raw = ("\n".join(rows) + "\n").encode()
    path = tmp_path / "reviews.csv"
    path.write_bytes(raw)
    monkeypatch.setattr(training, "DATA_PATH", path)
    monkeypatch.setattr(training, "SOURCE_MD5", hashlib.md5(raw).hexdigest())
    texts, labels, preparation = training.read_reviews()
    assert preparation["raw_rows"] == 64
    assert preparation["duplicates_removed"] == 2
    assert preparation["unique_texts_with_conflicting_labels"] == 1
    assert preparation["empty_after_cleaning"] == 1
    assert len(texts) == len(set(texts)) == 60
    dev_x, test_x, dev_y, _ = train_test_split(texts, labels, test_size=0.2, stratify=labels, random_state=42)
    train_x, val_x = train_test_split(dev_x, test_size=0.2, stratify=dev_y, random_state=42)
    assert not (set(train_x) & set(val_x) or set(train_x) & set(test_x) or set(val_x) & set(test_x))


def test_dataset_checksum_is_required_before_parsing(tmp_path, monkeypatch):
    import pytest
    path = tmp_path / "wrong.csv"
    path.write_text("not the pinned release")
    monkeypatch.setattr(training, "DATA_PATH", path)
    with pytest.raises(ValueError, match="unmodified b.csv"):
        training.read_reviews()


def test_training_exports_loadable_original_pipeline(tmp_path, monkeypatch, capsys):
    import json
    from nlp.sentiment import load_sentiment_model
    phrases = {"negative": "awful dirty rude terrible", "neutral": "ordinary average basic adequate", "positive": "excellent friendly wonderful clean"}
    texts = [f"{phrase} hotel room example {i}" for label, phrase in phrases.items() for i in range(40)]
    labels = [label for label in phrases for _ in range(40)]
    monkeypatch.setattr(training, "read_reviews", lambda: (texts, labels, {"retained_rows": 120}))
    path = tmp_path / "export.joblib"
    monkeypatch.setattr(training, "MODEL_PATH", path)
    training.main()
    report = json.loads(capsys.readouterr().out)
    restored = load_sentiment_model(path)
    assert restored.confidence_threshold == report["decision_threshold"] == 0.5
    assert restored.pipeline.named_steps["tfidf"].ngram_range == (1, 2)
    assert restored.pipeline.named_steps["tfidf"].min_df == 3
    assert restored.pipeline.named_steps["classifier"].class_weight == "balanced"
    assert restored.pipeline.named_steps["classifier"].random_state == 42
    assert restored.pipeline.named_steps["classifier"].max_iter == 500
    assert not list(tmp_path.glob("tmp*.joblib"))
