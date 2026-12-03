"""Validate source provenance and bounded, inspectable corpus annotations."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[1]
COUNTRIES = {"PRT", "KGZ", "TUR", "FRA", "THA"}


def sha256_bytes(payload: bytes) -> str:
    """Hash exact bytes, without newline or Unicode normalization."""
    return hashlib.sha256(payload).hexdigest()


def extract_html_section(html: bytes, selector: str) -> str:
    """Extract an explicitly selected section; never fall back to the whole page."""
    soup = BeautifulSoup(html, "html.parser")
    matches = soup.select(selector)
    if len(matches) != 1:
        raise ValueError("The section selector must match exactly one element")
    section = matches[0]
    for node in section.select("script, style, nav, footer, header, form, template, noscript"):
        node.decompose()
    text = section.get_text("\n", strip=True)
    if not text:
        raise ValueError("The selected section contains no usable text")
    # Extracted text is untrusted data; this function is not an injection detector.
    return text


def read_jsonl(path: Path) -> list[dict]:
    """Reject malformed rows and duplicate record identifiers."""
    records = []
    seen = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict) or not isinstance(record.get("id"), str):
            raise ValueError(f"Invalid record on line {number}")
        if record["id"] in seen:
            raise ValueError(f"Duplicate record: {record['id']}")
        seen.add(record["id"])
        records.append(record)
    return records


def validate_record(record: dict, schema: dict) -> None:
    """Check structural metadata and semantic provenance invariants."""
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(record)
    url = urlsplit(record["source_url"])
    if url.scheme != "https" or not url.hostname or url.username or url.password or url.fragment:
        raise ValueError("An HTTPS source URL without credentials or fragments is required")
    if record["destination_country"] not in COUNTRIES:
        raise ValueError("Unsupported destination")
    if record["scope"]["citizenship_mode"] == "listed" and not record["scope"]["citizenships"]:
        raise ValueError("Listed citizenship scope cannot be empty")
    if record["scope"]["citizenship_mode"] != "listed" and record["scope"]["citizenships"]:
        raise ValueError("Only a listed scope may contain citizenship codes")
    if record["scope"]["citizenship_mode"] == "unknown" and record["answer_eligible"]:
        raise ValueError("Unknown citizenship applicability cannot support an answer")
    for field in ("published_at", "updated_at"):
        if record[field] and date.fromisoformat(record[field]) > date.fromisoformat(record["retrieved_at"]):
            raise ValueError(f"{field} is later than retrieval")
    if record["effective_from"] and record["effective_to"]:
        if record["effective_from"] > record["effective_to"]:
            raise ValueError("Invalid effective interval")
    content = record["content"]
    if content["text_sha256"] != sha256_bytes(content["text"].encode("utf-8")):
        raise ValueError("Annotation checksum mismatch")
    if content["evidence_sha256"] != sha256_bytes(content["evidence_excerpt"].encode("utf-8")):
        raise ValueError("Evidence checksum mismatch")
    if record["rights"]["full_document_redistribution_allowed"]:
        raise ValueError("Phase 2 corpus does not permit full-document redistribution")
    if record["answer_eligible"]:
        if record["schema_version"] != "1.1" or record["review_status"] != "reviewed_claim":
            raise ValueError("Eligible claims require versioned claim-level review")
        if record["freshness_status"] != "reviewed_as_of":
            raise ValueError("Eligible claims need an explicit as-of review")
        review = record.get("answer_review", {})
        if not all(review.get(key) is True for key in ("evidence_verified", "applicability_verified", "rights_verified")):
            raise ValueError("Evidence, applicability and rights must each be verified")
        if review.get("checked_at") != record["reviewed_at"]:
            raise ValueError("Claim review date mismatch")
        if not record["rights"].get("use_basis") or not content["evidence_excerpt"]:
            raise ValueError("Eligible claims need evidence and a specific reuse basis")
        if review["review_expires_at"] < review["checked_at"]:
            raise ValueError("Review expiration precedes review")
        if record["reviewed_at"] < record["retrieved_at"]:
            raise ValueError("Claim review cannot precede evidence acquisition")


def validate_answer_readiness(record: dict, *, as_of: date) -> None:
    """Check an explicitly dated corpus review, without evaluating a traveller."""
    if not record["answer_eligible"]:
        raise ValueError("Record is not answer eligible")
    review = record["answer_review"]
    if not (date.fromisoformat(review["checked_at"]) <= as_of <= date.fromisoformat(review["review_expires_at"])):
        raise ValueError("A current source review is required")
    if record["effective_from"] and as_of < date.fromisoformat(record["effective_from"]):
        raise ValueError("Rule is not effective on the requested audit date")
    if record["effective_to"] and as_of > date.fromisoformat(record["effective_to"]):
        raise ValueError("Rule has expired on the requested audit date")


def validate_corpus(records: list[dict], sources: list[dict], schema: dict) -> dict:
    """Validate source joins and excerpts before any future indexing step."""
    source_map = {source["id"]: source for source in sources}
    if len(source_map) != len(sources):
        raise ValueError("Duplicate source identifier")
    for source in sources:
        observation = source["http_observation"]
        expected_hash = observation.get("response_sha256") if observation.get("status") == 200 else None
        if source["source_content_sha256"] != expected_hash:
            raise ValueError("Error response must not be hashed as source document content")
        if source["verification_status"] == "content_verified" and not source["authority_evidence"]:
            raise ValueError("Verified source needs authority evidence")
    ids = set()
    for record in records:
        if record["id"] in ids:
            raise ValueError("Duplicate corpus identifier")
        ids.add(record["id"])
        validate_record(record, schema)
        source = source_map[record["source_id"]]
        if record["source_url"] != source["url"] or record["destination_country"] != source["destination_country"]:
            raise ValueError("Source provenance mismatch")
        if record["publisher"] != source["publisher"] or record["source_language"] != source["language"]:
            raise ValueError("Publisher or language mismatch")
        if record["id"].split("-", 1)[0] != record["destination_country"].lower():
            raise ValueError("Record identifier and country mismatch")
        if source["verification_status"] != "content_verified":
            raise ValueError("Unverified sources cannot enter the pilot corpus")
        if record["source_content_sha256"] != source["source_content_sha256"]:
            raise ValueError("Source byte checksum mismatch")
        if not record["reviewed_at"]:
            raise ValueError("Source review date is required")
        if record["answer_eligible"]:
            review = record["answer_review"]
            observations = {o["id"]: o for o in source.get("review_observations", [])}
            observation = observations.get(review["source_observation_id"])
            if observation is None or observation["url"] != record["source_url"]:
                raise ValueError("Claim review has no matching source observation")
            if observation["retrieved_at"] != record["retrieved_at"]:
                raise ValueError("Evidence acquisition date mismatch")
            if source["rights"].get("factual_summary_usable") is not True:
                raise ValueError("Source rights do not support this factual summary")
            for identity in review.get("supporting_source_ids", []):
                supporting = source_map.get(identity)
                if supporting is None or supporting["verification_status"] != "content_verified":
                    raise ValueError("Supporting source has not been verified")
    return {"records": len(records), "sources": len({r["source_id"] for r in records}),
            "destinations": sorted({r["destination_country"] for r in records})}


def verify_manifest(base: Path, manifest: dict) -> None:
    """Verify project-relative payloads, rejecting traversal and absolute paths."""
    root = base.resolve()
    for name, expected in manifest["files"].items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
            raise ValueError("Unsafe manifest path")
        resolved = (root / path).resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("Manifest path escapes root")
        if sha256_bytes(resolved.read_bytes()) != expected:
            raise ValueError(f"Checksum mismatch: {name}")


def validate_evaluation_sets(dev: list[dict], final: list[dict]) -> None:
    """Keep final questions separate; this utility never tunes a retriever."""
    def key(item):
        return re.sub(r"\W+", " ", item["question"].casefold()).strip()

    if len(final) < 20:
        raise ValueError("At least 20 final questions are required")
    all_rows = dev + final
    if len({r["id"] for r in all_rows}) != len(all_rows):
        raise ValueError("Evaluation IDs overlap")
    if {key(r) for r in dev} & {key(r) for r in final}:
        raise ValueError("Development and final questions overlap")
    for split, rows in (("development", dev), ("final", final)):
        if len({key(r) for r in rows}) != len(rows):
            raise ValueError("Duplicate question within split")
        for row in rows:
            if row["split"] != split or row["language"] not in {"ru", "en"}:
                raise ValueError("Invalid evaluation split or language")
            if row["expected_status"] not in {"limited_evidence", "needs_clarification", "abstained"}:
                raise ValueError("Unknown Phase 2 evaluation status")


def validate_references(questions: list[dict], references: list[dict], records: list[dict], sources: list[dict]) -> None:
    """Validate curated oracles; never run or tune retrieval on the final set."""
    question_map = {q["id"]: q for q in questions}
    record_map = {r["id"]: r for r in records}
    source_map = {s["id"]: s for s in sources}
    reference_schema = json.loads((ROOT / "documents/reference.schema.json").read_text(encoding="utf-8"))
    reference_validator = Draft202012Validator(reference_schema, format_checker=FormatChecker())
    if len(references) != len(questions) or {r["id"] for r in references} != set(question_map):
        raise ValueError("Each frozen question requires one reference answer")
    for reference in references:
        reference_validator.validate(reference)
        question = question_map[reference["id"]]
        if reference["split"] != question["split"] or reference["question_sha256"] != sha256_bytes(question["question"].encode("utf-8")):
            raise ValueError("Reference does not match the frozen question")
        if reference["status"] not in {"answerable", "clarification_required", "unsupported"}:
            raise ValueError("Invalid reference status")
        if not reference["reference_answer"].strip():
            raise ValueError("Empty reference answer")
        if reference["status"] == "clarification_required" and not reference["missing_information"]:
            raise ValueError("Clarification needs explicit missing information")
        if reference["status"] == "unsupported" and not reference["policy_basis"]:
            raise ValueError("Abstention must have a reason")
        if reference["status"] == "answerable" and not reference["evidence"]:
            raise ValueError("Answerable references require official evidence")
        if reference["status"] == "answerable" and reference["claim_type"] == "regulatory":
            if not reference["evidence"] or any(e["record_id"] is None for e in reference["evidence"]):
                raise ValueError("Regulatory answers require eligible claim records")
        for evidence in reference["evidence"]:
            source = source_map[evidence["source_id"]]
            if source["verification_status"] != "content_verified" or evidence["url"] != source["url"] or not evidence["section"]:
                raise ValueError("Unverified reference source or locator")
            if evidence["record_id"]:
                record = record_map[evidence["record_id"]]
                if not record["answer_eligible"] or record["source_id"] != evidence["source_id"]:
                    raise ValueError("Reference cites an ineligible or different claim")
                if record["destination_country"] != question["destination_country"]:
                    raise ValueError("Reference claim belongs to another destination")
                scope = record["scope"]
                if scope["citizenship_mode"] == "listed" and question["citizenship"] not in scope["citizenships"]:
                    raise ValueError("Reference claim belongs to another citizenship")
                if question["citizenship"] in scope.get("excluded_citizenships", []):
                    raise ValueError("Reference citizenship is excluded from this claim")
                if reference["status"] == "answerable" and (question["passport_type"] not in scope["passport_types"] or question["purpose"] not in scope["purposes"]):
                    raise ValueError("Reference passport or purpose is unsupported")
            elif evidence["basis"] != "document_observation":
                raise ValueError("Unindexed evidence is limited to document observations")


def main() -> None:
    registry = json.loads((ROOT / "documents/source_registry.json").read_text(encoding="utf-8"))
    schema = json.loads((ROOT / "documents/document.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    records = read_jsonl(ROOT / "documents/pilot_kgz/records.jsonl")
    for path in sorted((ROOT / "documents/corpus").glob("*.jsonl")):
        records.extend(read_jsonl(path))
    result = validate_corpus(records, registry["sources"], schema)
    dev = read_jsonl(ROOT / "documents/evaluation/development.jsonl")
    final = read_jsonl(ROOT / "documents/evaluation/final.jsonl")
    validate_evaluation_sets(dev, final)
    reference_count = 0
    for questions, name in ((dev, "development"), (final, "final")):
        reference_path = ROOT / f"documents/evaluation/{name}_references.jsonl"
        if reference_path.exists():
            references = read_jsonl(reference_path)
            validate_references(questions, references, records, registry["sources"])
            reference_count += len(references)
    manifest = json.loads((ROOT / "documents/manifest.json").read_text(encoding="utf-8"))
    verify_manifest(ROOT, manifest)
    freeze_path = ROOT / "documents/evaluation/question_freeze.json"
    if freeze_path.exists():
        verify_manifest(ROOT, json.loads(freeze_path.read_text(encoding="utf-8")))
    audit_date = date.fromisoformat(registry["audit_date"])
    eligible_counts = {}
    for record in records:
        if record["answer_eligible"]:
            validate_answer_readiness(record, as_of=audit_date)
            country = record["destination_country"]
            eligible_counts[country] = eligible_counts.get(country, 0) + 1
    print(json.dumps({**result, "answer_eligible_by_country": eligible_counts,
                      "development_questions": len(dev), "final_questions": len(final),
                      "reference_answers": reference_count, "audited_as_of": str(audit_date)}, indent=2))


if __name__ == "__main__":
    main()
