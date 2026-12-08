"""Load independently authored claims; never import the academic records."""
import json
import re
from datetime import date
from urllib.parse import urlsplit

from rag.corpus import COUNTRIES, sha256_bytes

CLOUD_SOURCE = "cloud_corpus/v1.json"
CLOUD_COVERAGE = "cloud_corpus/coverage_v1.json"
CLOUD_EXTERNAL_REVIEW = "cloud_corpus/external_review_v1.json"
CLOUD_PILOT_INDEX = "data/processed/rag_index_cloud_pilot_v1"
# Scope of a potential controlled pilot, not an approval. Visa answers stay local.
EU_PILOT_RECORDS = frozenset({"fra-eu-passport", "fra-eu-stay", "prt-eu-passport", "prt-eu-stay"})


def load_cloud(root):
    source_bytes = (root / CLOUD_SOURCE).read_bytes()
    data = json.loads(source_bytes)
    review_path = root / CLOUD_EXTERNAL_REVIEW
    reviewed_ids = set()
    if review_path.exists():
        review = json.loads(review_path.read_text(encoding="utf-8"))
        if (not isinstance(review, dict) or set(review) != {"corpus_sha256", "record_ids"}
                or review["corpus_sha256"] != sha256_bytes(source_bytes)
                or not isinstance(review["record_ids"], list)
                or any(not isinstance(identity, str) or identity not in EU_PILOT_RECORDS
                       for identity in review["record_ids"])):
            raise ValueError("Invalid cloud external review")
        reviewed_ids = set(review["record_ids"])
        if len(reviewed_ids) != len(review["record_ids"]):
            raise ValueError("Duplicate cloud external review record")
    return _load_claims(data, "cloud-v1", reviewed_ids)


def load_cloud_coverage(root):
    return _load_claims(json.loads((root / CLOUD_COVERAGE).read_bytes()), "coverage-v1", frozenset())


def _load_claims(data, version, reviewed_ids):
    checked = date.fromisoformat(data["reviewed_at"])
    expires = date.fromisoformat(data["review_expires_at"])
    if data["version"] != version or expires < checked:
        raise ValueError("Invalid cloud corpus version or review window")
    sources = data["sources"]
    for source in sources.values():
        url = urlsplit(source["url"])
        if url.scheme != "https" or not url.hostname or url.username or not source["basis"]:
            raise ValueError("Invalid official source provenance")
    records = []
    seen = set()
    for claim in data["claims"]:
        identity = claim["id"]
        country = identity.split("-", 1)[0].upper()
        if identity in seen or country not in COUNTRIES:
            raise ValueError("Invalid cloud record identity")
        seen.add(identity)
        rights = data["permissions"]
        if rights != {"storage": True, "display": True, "external_processing": False}:
            raise ValueError("Cloud v1 permits only its reviewed local-use basis")
        source_id = claim["source"]
        source = sources[source_id]
        citizens = claim["citizenships"]
        exclusions = claim.get("excluded_citizenships", [])
        for code in citizens + exclusions:
            if not re.fullmatch("[A-Z]{3}", code):
                raise ValueError("Invalid citizenship scope")
        if set(citizens) & set(exclusions) or not claim["conditions"] or not claim["exceptions"]:
            raise ValueError("Unbounded claim scope")
        effective = claim.get("effective_from")
        if effective and date.fromisoformat(effective) > checked:
            raise ValueError("Claim not yet effective at review")
        text = claim["summary"]
        if not text.strip() or not claim["section"] or not claim["topics"]:
            raise ValueError("Incomplete cloud annotation")
        records.append({
            "id": identity, "destination_country": country, "source_id": source_id,
            "source_url": source["url"], "title": source["title"], "publisher": source["publisher"],
            "locator": {"section": claim["section"]}, "topics": claim["topics"],
            "retrieved_at": str(checked), "published_at": None, "updated_at": None,
            "effective_from": effective, "effective_to": None, "answer_eligible": True,
            "rights": {**rights, "use_basis": source["basis"], "external_processing": identity in reviewed_ids},
            "content": {"text": text, "text_sha256": sha256_bytes(text.encode("utf-8")),
                        "evidence_excerpt": ""},
            "scope": {"citizenship_mode": "listed" if citizens else "general_conditional",
                      "citizenships": citizens, "excluded_citizenships": exclusions,
                      "passport_types": ["ordinary"], "purposes": ["tourism"],
                      "conditions": claim["conditions"], "exceptions": claim["exceptions"],
                      "unsupported_cases": claim["unsupported_cases"]},
            "answer_review": {"checked_at": str(checked), "review_expires_at": str(expires),
                              "conflict_status": "no_material_conflict_for_scoped_claim",
                              "supporting_source_ids": claim.get("supporting_sources", [])},
        })
        if not set(records[-1]["answer_review"]["supporting_source_ids"]).issubset(sources):
            raise ValueError("Invalid supporting source")
    if not reviewed_ids <= seen:
        raise ValueError("Cloud external review refers to a missing record")
    return records, sources
