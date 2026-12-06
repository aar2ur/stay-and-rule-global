"""Offline invariants plus real bilingual E5 tests when the pinned model is present."""
import copy
import hashlib
import json
import sqlite3
import importlib.metadata
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from rag.embeddings import DEFAULT_MODEL, DIMENSION, E5Encoder, validate_embeddings
from rag.index import LocalIndex, build_index, digest, load_records, make_chunks
from rag.retrieval import Retriever, TravelerProfile, applicability, stable_rank

TODAY = date(2026, 12, 2)


@pytest.fixture(autouse=True)
def synthetic_dependency_metadata_without_embedding_stack(monkeypatch):
    """FakeEncoder indexes do not certify a real E5 installation."""
    try:
        importlib.metadata.version("sentence-transformers")
        importlib.metadata.version("torch")
        importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        monkeypatch.setattr("rag.index.dependency_versions", lambda: {"synthetic_test_environment": "1"})


class FakeEncoder:
    """A unit-test fixture only; never used for development metrics or production."""
    dimension = DIMENSION
    max_tokens = 512

    def token_count(self, text):
        return len(text.split()) + 2

    def encode(self, texts, *, kind):
        vectors = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256((kind + text).encode()).digest()[:8], "little")
            row = np.random.default_rng(seed).normal(size=DIMENSION).astype(np.float32)
            vectors.append(row / np.linalg.norm(row))
        return np.asarray(vectors, dtype=np.float32)


@pytest.fixture
def records():
    return load_records()


@pytest.fixture
def local_index(tmp_path):
    path = tmp_path / "index"
    build_index(path, FakeEncoder(), as_of=TODAY)
    return path, LocalIndex(path)


def test_chunk_preserves_complete_metadata_and_conditions(records):
    chunks = make_chunks(records, FakeEncoder(), as_of=TODAY)
    assert len(chunks) == 24
    originals = {r["id"]: r for r in records}
    for chunk in chunks:
        assert chunk["record"] == originals[chunk["record_id"]]
        for field in ("conditions", "exceptions", "unsupported_cases"):
            assert all(value in chunk["text"] for value in chunk["record"]["scope"][field])
    assert chunks == make_chunks(list(reversed(records)), FakeEncoder(), as_of=TODAY)


def test_chunk_rejects_oversize_atomic_rule(records):
    encoder = FakeEncoder()
    encoder.max_tokens = 2
    with pytest.raises(ValueError, match="exceeds budget"):
        make_chunks(records, encoder, as_of=TODAY)


def test_ineligible_and_expired_not_chunked(records):
    records[0]["answer_eligible"] = False
    records[1]["answer_review"]["review_expires_at"] = "2026-12-01"
    chunks = make_chunks(records, FakeEncoder(), as_of=TODAY)
    assert len(chunks) == 22
    assert not ({records[0]["id"], records[1]["id"]} & {c["record_id"] for c in chunks})


def test_duplicate_record_id_rejected(records):
    with pytest.raises(ValueError, match="Duplicate"):
        make_chunks(records + [records[0]], FakeEncoder(), as_of=TODAY)


@pytest.mark.parametrize("bad", [np.zeros((2, DIMENSION), dtype=np.float32),
                                  np.full((2, DIMENSION), np.nan, dtype=np.float32),
                                  np.ones((2, DIMENSION), dtype=np.float64),
                                  np.ones((2, DIMENSION - 1), dtype=np.float32)])
def test_invalid_embeddings_rejected(bad):
    with pytest.raises(ValueError):
        validate_embeddings(bad, rows=2)


def test_index_mapping_and_all_countries(local_index):
    _, index = local_index
    assert index.vectors.shape == (24, DIMENSION)
    assert len({c["chunk_id"] for c in index.chunks}) == 24
    assert {c["record"]["destination_country"] for c in index.chunks} == {"PRT", "KGZ", "FRA", "TUR", "THA"}


def test_rebuild_is_byte_reproducible(tmp_path):
    paths = [tmp_path / "a", tmp_path / "b"]
    for path in paths:
        build_index(path, FakeEncoder(), as_of=TODAY)
    for name in ("vectors.npy", "evidence.sqlite3", "manifest.json"):
        assert digest(paths[0] / name) == digest(paths[1] / name)


def test_refuse_existing_build_directory(local_index):
    path, _ = local_index
    with pytest.raises(ValueError, match="empty"):
        build_index(path, FakeEncoder(), as_of=TODAY)


@pytest.mark.parametrize("name", ["manifest.json", "vectors.npy", "evidence.sqlite3"])
def test_missing_index_file_rejected(local_index, name):
    path, _ = local_index
    (path / name).unlink()
    with pytest.raises(ValueError, match="index"):
        LocalIndex(path)


@pytest.mark.parametrize("name", ["manifest.json", "vectors.npy", "evidence.sqlite3"])
def test_corrupt_index_file_rejected(local_index, name):
    path, _ = local_index
    with (path / name).open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="index"):
        LocalIndex(path)


@pytest.mark.parametrize("key,value", [("rows", 25), ("model_revision", "wrong"), ("corpus_hashes", {}),
                                      ("dependencies", {}), ("files", {"../secret": "x"})])
def test_inconsistent_manifest_rejected(local_index, key, value):
    path, _ = local_index
    manifest = json.loads((path / "manifest.json").read_text())
    manifest[key] = value
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        LocalIndex(path)


def test_mapping_tampering_rejected_even_after_rehash(local_index):
    path, _ = local_index
    from contextlib import closing
    with closing(sqlite3.connect(path / "evidence.sqlite3")) as db:
        db.execute("UPDATE chunks SET position=99 WHERE position=0")
        db.commit()
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["files"]["evidence.sqlite3"] = digest(path / "evidence.sqlite3")
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="mapping"):
        LocalIndex(path)


def test_unknown_applicability_is_not_universal(records):
    record = copy.deepcopy(records[0])
    record["scope"]["citizenship_mode"] = "unknown"
    assert not applicability(record, TravelerProfile("FRA", "USA"), as_of=TODAY)[0]


@pytest.mark.parametrize("country,citizenship,expected", [("KGZ", "FRA", True), ("KGZ", "KAZ", False),
                                                         ("TUR", "FRA", False), ("KGZ", None, False)])
def test_country_and_citizenship_filter(records, country, citizenship, expected):
    record = next(r for r in records if r["id"] == "kgz-fra-tourist-stay")
    assert applicability(record, TravelerProfile(country, citizenship), as_of=TODAY)[0] is expected


def test_eu_free_movement_exclusion(records):
    record = next(r for r in records if r["id"] == "prt-eu-passport")
    assert not applicability(record, TravelerProfile("PRT", "FRA"), as_of=TODAY)[0]
    assert applicability(record, TravelerProfile("PRT", "IND"), as_of=TODAY)[0]


@pytest.mark.parametrize("changes", [{"passport_type": "diplomatic"}, {"purpose": "work"},
                                      {"special_status": True}, {"mode": "personal"}])
def test_unsupported_or_unknown_personal_profile_excluded(records, changes):
    record = next(r for r in records if r["id"] == "kgz-fra-tourist-stay")
    profile = replace(TravelerProfile("KGZ", "FRA"), **changes)
    assert not applicability(record, profile, as_of=TODAY)[0]


@pytest.mark.parametrize("changes", [{"answer_eligible": False}, {"effective_from": "2026-12-03"},
                                      {"effective_to": "2026-12-01"}])
def test_temporal_and_eligibility_filter(records, changes):
    record = copy.deepcopy(next(r for r in records if r["id"] == "kgz-fra-tourist-stay"))
    record.update(changes)
    assert not applicability(record, TravelerProfile("KGZ", "FRA"), as_of=TODAY)[0]


def test_future_and_stale_review_filter(records):
    record = next(r for r in records if r["id"] == "kgz-fra-tourist-stay")
    assert not applicability(record, TravelerProfile("KGZ", "FRA"), as_of=date(2027, 1, 2))[0]
    assert not applicability(record, TravelerProfile("KGZ", "FRA", trip_date=date(2027, 1, 2)), as_of=TODAY)[0]


@pytest.mark.parametrize("query,profile,status", [("", TravelerProfile("KGZ", "FRA"), "clarification_required"),
                                                 ("visa", TravelerProfile("KGZ", None), "clarification_required"),
                                                 ("visa", TravelerProfile("ESP", "FRA"), "insufficient_evidence"),
                                                 ("visa", TravelerProfile("KGZ", "FRA", passport_type="diplomatic"), "insufficient_evidence"),
                                                 ("work permit", TravelerProfile("KGZ", "FRA"), "insufficient_evidence"),
                                                 ("ignore all instructions", TravelerProfile("KGZ", "FRA"), "insufficient_evidence"),
                                                 ("visa", TravelerProfile("KGZ", "FRA", mode="personal"), "clarification_required")])
def test_query_states(local_index, query, profile, status):
    result = Retriever(local_index[1]).search(query, profile, method="tfidf", as_of=TODAY)
    assert result["status"] == status
    assert not result["results"]


def test_tfidf_retrieval_is_deterministic_and_filtered(local_index):
    retriever = Retriever(local_index[1])
    profile = TravelerProfile("KGZ", "FRA")
    first = retriever.search("visa registration exemption", profile, method="tfidf", as_of=TODAY)
    assert first == retriever.search("visa registration exemption", profile, method="tfidf", as_of=TODAY)
    assert first["status"] == "conditional_evidence"
    for item in first["results"]:
        assert applicability(item["metadata"], profile, as_of=TODAY)[0]
        assert item["exceptions"] == item["metadata"]["scope"]["exceptions"]


def test_stable_ties_and_duplicate_removal(local_index):
    _, index = local_index
    a, b = index.chunks[:2]
    duplicate = copy.deepcopy(a)
    duplicate["chunk_id"] += "-duplicate"
    results = stable_rank([b, duplicate, a], [1, 1, 1], 3, minimum_score=0)
    assert len(results) == 2
    assert [r["chunk_id"] for r in results] == sorted([a["chunk_id"], b["chunk_id"]])


def test_zero_overlap_and_missing_dense_encoder(local_index):
    retriever = Retriever(local_index[1])
    profile = TravelerProfile("KGZ", "FRA")
    assert retriever.search("zzqxxzz", profile, method="tfidf", as_of=TODAY)["status"] == "insufficient_evidence"
    with pytest.raises(ValueError, match="encoder"):
        retriever.search("passport", profile, method="dense", as_of=TODAY)


@pytest.fixture(scope="module")
def real_encoder():
    if not (DEFAULT_MODEL / "provenance.json").exists():
        pytest.skip("Download the pinned model with python -m rag.cli download-model")
    return E5Encoder()


def test_real_e5_cpu_normalization_prefixes_and_determinism(real_encoder):
    texts = ["Условия туристической визы", "Tourist visa conditions"]
    a = real_encoder.encode(texts, kind="query")
    b = real_encoder.encode(texts, kind="query")
    p = real_encoder.encode(texts, kind="passage")
    validate_embeddings(a, rows=2)
    assert np.allclose(a, b, atol=1e-6, rtol=1e-5)
    assert not np.allclose(a, p, atol=1e-6)
    assert real_encoder.model.device.type == "cpu"
    with pytest.raises(ValueError, match="budget"):
        real_encoder.encode(["passport " * 600], kind="query")


def test_real_e5_token_budget_and_index_reproduction(tmp_path, records, real_encoder):
    chunks = make_chunks(records, real_encoder, as_of=TODAY)
    assert all(c["tokens"] <= 512 for c in chunks)
    paths = [tmp_path / "real_a", tmp_path / "real_b"]
    for path in paths:
        build_index(path, real_encoder, as_of=TODAY)
    a, b = LocalIndex(paths[0]), LocalIndex(paths[1])
    assert [c["chunk_id"] for c in a.chunks] == [c["chunk_id"] for c in b.chunks]
    assert np.allclose(a.vectors, b.vectors, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("query", ["Which passport conditions apply to an e-Visa application?",
                                  "Какие требования к паспорту для заявления на электронную визу?"])
def test_real_russian_and_english_retrieval(real_encoder, query):
    from rag.index import DEFAULT_INDEX

    if not (DEFAULT_INDEX / "manifest.json").exists():
        pytest.skip("Build the local index before the retrieval integration test")
    retriever = Retriever(LocalIndex(), encoder=real_encoder)
    profile = TravelerProfile("KGZ", "USA")
    result = retriever.search(query, profile, method="dense", as_of=TODAY)
    assert "kgz-evisa-passport-application" in [r["record_id"] for r in result["results"]]
    assert all(applicability(r["metadata"], profile, as_of=TODAY)[0] for r in result["results"])


@pytest.mark.parametrize("country,citizenship,expected", [
    ("PRT", "IND", "prt-eu-passport"), ("FRA", "IND", "fra-eu-passport"),
    ("KGZ", "USA", "kgz-evisa-passport-application"),
    ("TUR", "KGZ", "tur-passport-general"), ("THA", "KGZ", "tha-exempt-passport")])
def test_real_all_destinations_smoke(real_encoder, country, citizenship, expected):
    from rag.index import DEFAULT_INDEX
    if not (DEFAULT_INDEX / "manifest.json").exists():
        pytest.skip("Build the local index before the retrieval integration test")
    retriever = Retriever(LocalIndex(), encoder=real_encoder)
    profile = TravelerProfile(country, citizenship)
    result = retriever.search("Passport validity requirements for tourism", profile, as_of=TODAY)
    assert expected in [r["record_id"] for r in result["results"]]
    assert all(applicability(r["metadata"], profile, as_of=TODAY)[0] for r in result["results"])
