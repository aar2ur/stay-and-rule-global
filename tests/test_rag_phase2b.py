"""Exercise reviewed eligibility and source-grounded reference failure modes."""

import copy
import json
from datetime import date

import pytest
from jsonschema import ValidationError

from rag.corpus import (
    ROOT, read_jsonl, validate_answer_readiness, validate_corpus,
    validate_record, validate_references, verify_manifest,
)


@pytest.fixture
def corpus():
    schema = json.loads((ROOT / "documents/document.schema.json").read_text(encoding="utf-8"))
    registry = json.loads((ROOT / "documents/source_registry.json").read_text(encoding="utf-8"))
    records = [r for path in sorted((ROOT / "documents/corpus").glob("*.jsonl")) for r in read_jsonl(path)]
    return schema, registry["sources"], records


def test_each_destination_has_multiple_reviewed_usable_claims(corpus):
    schema, sources, records = corpus
    validate_corpus(records, sources, schema)
    assert {r["destination_country"] for r in records} == {"PRT", "KGZ", "TUR", "FRA", "THA"}
    for country in ("PRT", "KGZ", "TUR", "FRA", "THA"):
        eligible = [r for r in records if r["destination_country"] == country and r["answer_eligible"]]
        assert len(eligible) >= 3
        for record in eligible:
            validate_answer_readiness(record, as_of=date(2026, 12, 2))


@pytest.mark.parametrize("flag", ["evidence_verified", "applicability_verified", "rights_verified"])
def test_individual_review_failures_prevent_eligibility(corpus, flag):
    schema, _, records = corpus
    record = copy.deepcopy(records[0])
    record["answer_review"][flag] = False
    with pytest.raises(ValueError, match="each be verified"):
        validate_record(record, schema)


def test_legacy_flag_flip_does_not_make_old_pilot_usable(corpus):
    schema, _, _ = corpus
    legacy = read_jsonl(ROOT / "documents/pilot_kgz/records.jsonl")[0]
    legacy["answer_eligible"] = True
    with pytest.raises(ValueError, match="versioned claim-level review"):
        validate_record(legacy, schema)


def test_unknown_freshness_or_missing_legal_use_cannot_be_enabled(corpus):
    schema, _, records = corpus
    record = copy.deepcopy(records[0])
    record["freshness_status"] = "unverified"
    with pytest.raises(ValueError, match="as-of review"):
        validate_record(record, schema)
    record["freshness_status"] = "reviewed_as_of"
    record["rights"].pop("use_basis")
    with pytest.raises(ValueError, match="reuse basis"):
        validate_record(record, schema)


def test_later_review_of_saved_evidence_is_valid_but_backdating_is_not(corpus):
    schema, _, records = corpus
    record = copy.deepcopy(records[0])
    record["retrieved_at"] = "2026-12-01"
    validate_record(record, schema)
    record["retrieved_at"] = "2026-12-03"
    with pytest.raises(ValueError, match="precede evidence"):
        validate_record(record, schema)


@pytest.mark.parametrize("as_of", [date(2026, 12, 1), date(2027, 1, 2)])
def test_review_window_does_not_certify_past_or_indefinite_validity(corpus, as_of):
    _, _, records = corpus
    with pytest.raises(ValueError, match="current source review"):
        validate_answer_readiness(records[0], as_of=as_of)


def test_effective_dates_are_separate_from_review_policy(corpus):
    _, _, records = corpus
    record = copy.deepcopy(records[0])
    record["effective_from"] = "2026-12-03"
    with pytest.raises(ValueError, match="not effective"):
        validate_answer_readiness(record, as_of=date(2026, 12, 2))
    record["effective_from"] = None
    record["effective_to"] = "2026-12-01"
    with pytest.raises(ValueError, match="expired"):
        validate_answer_readiness(record, as_of=date(2026, 12, 2))


@pytest.mark.parametrize("change", ["observation", "date", "rights", "supporting"])
def test_eligibility_is_bound_to_actual_reviewed_sources(corpus, change):
    schema, sources, records = copy.deepcopy(corpus)
    record = next(r for r in records if r["id"] == "kgz-registration-selected-30d")
    if change == "observation":
        record["answer_review"]["source_observation_id"] = "invented"
    elif change == "date":
        source = next(s for s in sources if s["id"] == record["source_id"])
        source["review_observations"][0]["retrieved_at"] = "2026-12-01"
    elif change == "rights":
        next(s for s in sources if s["id"] == record["source_id"])["rights"]["factual_summary_usable"] = False
    else:
        record["answer_review"]["supporting_source_ids"] = ["invented"]
    with pytest.raises(ValueError):
        validate_corpus(records, sources, schema)


def test_recovered_primary_rule_is_scoped_and_has_rendered_provenance(corpus):
    _, sources, records = corpus
    rule = next(r for r in records if r["id"] == "kgz-annex1-selected-visa-free")
    assert set(rule["scope"]["citizenships"]) == {"FRA", "PRT", "THA", "USA", "ISR"}
    assert "30" in rule["content"]["text"] and "60" in rule["content"]["text"]
    assert any("treat" in item.lower() for item in rule["scope"]["exceptions"])
    source = next(s for s in sources if s["id"] == rule["source_id"])
    assert source["edition"]["id"] == "58632"
    assert source["source_content_sha256"] is None
    assert len(source["rendered_text_sha256"]) == 64


def test_old_questions_are_byte_for_byte_frozen_and_both_oracles_validate(corpus):
    _, sources, records = corpus
    freeze = json.loads((ROOT / "documents/evaluation/question_freeze.json").read_text(encoding="utf-8"))
    assert freeze["files"]["documents/evaluation/final.jsonl"] == "a9264cae6049b5e5b08f7f90ef7f623d88d7d48320b1415ea5983480ef6eaa7b"
    verify_manifest(ROOT, freeze)
    for split in ("development", "final"):
        questions = read_jsonl(ROOT / f"documents/evaluation/{split}.jsonl")
        references = read_jsonl(ROOT / f"documents/evaluation/{split}_references.jsonl")
        validate_references(questions, references, records, sources)
        assert {r["id"] for r in references} == {q["id"] for q in questions}


@pytest.mark.parametrize("mutation", ["passport", "purpose", "citizenship", "country", "question", "source", "record", "policy", "missing"])
def test_reference_corruptions_are_rejected(corpus, mutation):
    _, sources, records = corpus
    questions = read_jsonl(ROOT / "documents/evaluation/final.jsonl")
    references = read_jsonl(ROOT / "documents/evaluation/final_references.jsonl")
    # final-006 is an answerable non-EU passport claim.
    if mutation == "passport":
        questions[5]["passport_type"] = "diplomatic"
    elif mutation == "purpose":
        questions[5]["purpose"] = "work"
    elif mutation == "citizenship":
        questions[5]["citizenship"] = "FRA"
    elif mutation == "country":
        questions[5]["destination_country"] = "THA"
    elif mutation == "question":
        questions[5]["question"] += " changed"
    elif mutation == "source":
        references[5]["evidence"][0]["url"] = "https://example.org/invented"
    elif mutation == "record":
        references[5]["evidence"][0]["record_id"] = None
        references[5]["evidence"][0]["basis"] = "document_observation"
    elif mutation == "policy":
        next(r for r in references if r["status"] == "unsupported")["policy_basis"] = ""
    else:
        references[3]["missing_information"] = []
    with pytest.raises((ValueError, ValidationError, KeyError)):
        validate_references(questions, references, records, sources)
