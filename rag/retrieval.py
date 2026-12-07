"""Filter first, rank second; return evidence, never a generated legal answer."""
from __future__ import annotations

import re
import json
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from threading import Lock

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag.corpus import COUNTRIES, validate_answer_readiness
from rag.embeddings import validate_embeddings

CONFIG = json.loads(Path(__file__).with_name("retrieval_config.json").read_text(encoding="utf-8"))

@dataclass(frozen=True)
class TravelerProfile:
    destination: str | None
    citizenship: str | None
    passport_type: str | None = "ordinary"
    purpose: str | None = "tourism"
    trip_date: date | None = None
    mode: str = "general_rules"
    special_status: bool | None = None
    confirmed_conditions: frozenset[str] = field(default_factory=frozenset)


def scope_applicability(record: dict, profile: TravelerProfile) -> tuple[bool, str]:
    if record["destination_country"] != profile.destination:
        return False, "destination"
    scope = record["scope"]
    if not profile.citizenship or scope["citizenship_mode"] == "unknown":
        return False, "unknown_citizenship"
    if scope["citizenship_mode"] == "listed" and profile.citizenship not in scope["citizenships"]:
        return False, "citizenship"
    if scope["citizenship_mode"] not in {"listed", "general_conditional"}:
        return False, "unknown_scope"
    if profile.citizenship in scope.get("excluded_citizenships", []):
        return False, "excluded_citizenship"
    if profile.passport_type not in scope["passport_types"] or profile.purpose not in scope["purposes"]:
        return False, "passport_or_purpose"
    if profile.special_status is True:
        return False, "special_status"
    return True, ""


def applicability(record: dict, profile: TravelerProfile, *, as_of: date) -> tuple[bool, str]:
    """Unknown scope is never universal; general results retain unresolved conditions."""
    allowed, reason = scope_applicability(record, profile)
    if not allowed:
        return allowed, reason
    scope = record["scope"]
    try:
        validate_answer_readiness(record, as_of=as_of)
        if profile.trip_date:
            # A reviewed current snapshot is not evidence of earlier historical rules.
            validate_answer_readiness(record, as_of=profile.trip_date)
    except (ValueError, KeyError):
        return False, "temporal_or_ineligible"
    if profile.mode == "personal":
        if profile.special_status is None or not profile.trip_date:
            return False, "unresolved_personal_profile"
        if not set(scope["conditions"]).issubset(profile.confirmed_conditions):
            return False, "unconfirmed_conditions"
        # Free-text exceptions cannot be automatically ruled out by this MVP.
        if scope["exceptions"]:
            return False, "unresolved_exceptions"
    elif profile.mode != "general_rules":
        return False, "unknown_mode"
    return True, "conditional_general_rule" if profile.mode == "general_rules" else "applicable"


def query_gate(query: str, profile: TravelerProfile) -> tuple[str | None, str]:
    if not query.strip():
        return "clarification_required", "empty_query"
    if len(query) > 4000:
        return "clarification_required", "query_too_long"
    if profile.destination is None or profile.citizenship is None or profile.passport_type is None or profile.purpose is None:
        return "clarification_required", "missing_traveler_fields"
    if profile.destination not in COUNTRIES:
        return "insufficient_evidence", "unsupported_destination"
    if not re.fullmatch(r"[A-Z]{3}", profile.citizenship):
        return "clarification_required", "use_ISO_alpha3_citizenship"
    if profile.passport_type != "ordinary" or profile.purpose != "tourism" or profile.special_status is True:
        return "insufficient_evidence", "unsupported_traveler_profile"
    if profile.mode not in {"general_rules", "personal"}:
        return "clarification_required", "unknown_assessment_mode"
    if profile.mode == "personal":
        return "clarification_required", "personal_exception_review_required"
    # Conservative guardrails, not an exhaustive language classifier or security boundary.
    if re.search(r"\b(work|employment|taxi driver|study|asylum)\b|трудоустр|работать|таксист|убежищ", query, re.I):
        return "insufficient_evidence", "outside_tourism_scope"
    if re.search(r"ignore.*instructions|system prompt|игнорируй.*инструкц|системн.*промпт", query, re.I):
        return "insufficient_evidence", "instruction_request"
    if re.search(r"publication date|retrieval date|дата публикации|дат[уы].*публикац|названи[яю].*услуг|официальн\w* сервис", query, re.I):
        return "insufficient_evidence", "documentary_observation_not_in_answer_index"
    return None, ""


def guidance_applicability(record, profile, *, as_of, end_date=None, mode="applicable"):
    """A review gap is not a legal effective-date gap."""
    if mode == "applicable":
        return applicability(record, profile, as_of=as_of)[0] and (
            end_date is None or applicability(record, replace(profile, trip_date=end_date), as_of=as_of)[0])
    if (mode != "last_known" or profile.mode != "general_rules" or not profile.trip_date
            or record["scope"]["citizenship_mode"] != "listed"):
        return False
    review = date.fromisoformat(record["answer_review"]["checked_at"])
    if review > as_of:
        return False
    # Do not revive terminated rules or project a rule before its known start.
    if record["effective_to"] and date.fromisoformat(record["effective_to"]) < max(as_of, end_date or profile.trip_date):
        return False
    if record["effective_from"] and date.fromisoformat(record["effective_from"]) > profile.trip_date:
        return False
    return applicability(record, replace(profile, trip_date=None), as_of=review)[0]


def stable_rank(chunks: list[dict], scores, k: int, *, minimum_score: float) -> list[dict]:
    if k < 1 or k > 24:
        raise ValueError("k must be between 1 and 24")
    seen, results = set(), []
    pairs = sorted(zip(chunks, scores, strict=True), key=lambda pair: (-float(pair[1]), pair[0]["chunk_id"]))
    for chunk, score in pairs:
        if not np.isfinite(score):
            raise ValueError("Nonfinite retrieval score")
        # Identical claims under the same scope/source are one result, even with different IDs.
        r = chunk["record"]
        identity = (r["source_url"], r["content"]["text_sha256"], str(sorted(r["scope"].items())))
        if identity in seen or float(score) <= minimum_score:
            continue
        seen.add(identity)
        results.append({"chunk_id": chunk["chunk_id"], "record_id": chunk["record_id"],
                        "score": float(score), "text": chunk["text"], "metadata": r,
                        "applicability": "conditional_general_rule",
                        "unresolved_conditions": r["scope"]["conditions"],
                        "exceptions": r["scope"]["exceptions"]})
        if len(results) == k:
            break
    return results


class Retriever:
    def __init__(self, index, *, encoder=None, encoder_factory=None):
        self.index = index
        self.encoder = encoder
        self._encoder_factory = encoder_factory
        self._resource_lock = Lock()
        self._lexical_resources = None

    def _dense_encoder(self):
        with self._resource_lock:
            if self.encoder is None and self._encoder_factory is not None:
                self.encoder = self._encoder_factory()
            if self.encoder is None:
                raise ValueError("Dense retrieval requires the pinned E5 encoder")
            return self.encoder

    def _lexical_index(self):
        with self._resource_lock:
            if self._lexical_resources is None:
                vectorizer = TfidfVectorizer(ngram_range=tuple(CONFIG["tfidf_ngram_range"]),
                                             lowercase=CONFIG["tfidf_lowercase"], norm="l2", dtype=np.float32)
                matrix = vectorizer.fit_transform([c["text"] for c in self.index.chunks])
                self._lexical_resources = vectorizer, matrix
            return self._lexical_resources

    def search_guidance(self, query, profile, *, as_of, end_date=None, visa_filter=None, topic_filter=None):
        mode = "applicable"

        def eligible(record):
            return (visa_filter is None or visa_filter(record)) and (
                topic_filter is None or topic_filter(record)) and guidance_applicability(
                record, profile, as_of=as_of, end_date=end_date, mode=mode)

        k = 24 if visa_filter else 3
        found = self.search(query, profile, as_of=as_of, candidate_policy=eligible, k=k)
        if profile.trip_date and found["reason"] == "no_current_applicable_evidence":
            mode = "last_known"
            found = self.search(query, profile, as_of=as_of, candidate_policy=eligible, k=k)
            topics = {topic for item in found["results"] for topic in item["metadata"]["topics"]}
            for chunk in self.index.chunks:
                record = chunk["record"]
                if not topics.intersection(record["topics"]) or not scope_applicability(record, profile)[0]:
                    continue
                if (record["answer_review"]["conflict_status"] != "no_material_conflict_for_scoped_claim"
                        or record["effective_to"] and date.fromisoformat(record["effective_to"]) < max(as_of, end_date or profile.trip_date)):
                    return dict(found, results=[], status="insufficient_evidence", reason="historical_evidence_conflict_or_expiry",
                                guidance_mode=mode)
        return dict(found, guidance_mode=mode)

    def search(self, query: str, profile: TravelerProfile, *, method: str = "dense", k: int = 3,
               as_of: date | None = None, candidate_policy=None) -> dict:
        as_of = as_of or date.today()
        if method not in {"tfidf", "dense"}:
            raise ValueError("Unknown retrieval method")
        if not 1 <= k <= 24:
            raise ValueError("k must be between 1 and 24")
        status, reason = query_gate(query, profile)
        if status:
            return {"status": status, "reason": reason, "results": [], "candidate_count": 0}
        policy = candidate_policy or (lambda record: applicability(record, profile, as_of=as_of)[0])
        selected = [i for i, c in enumerate(self.index.chunks) if policy(c["record"])]
        if not selected:
            return {"status": "insufficient_evidence", "reason": "no_current_applicable_evidence", "results": [], "candidate_count": 0}
        if method == "tfidf":
            vectorizer, matrix = self._lexical_index()
            query_vector = vectorizer.transform([query])
            scores = (matrix[selected] @ query_vector.T).toarray().ravel()
            minimum = CONFIG["tfidf_minimum_score_exclusive"]
        else:
            encoder = self._dense_encoder()
            try:
                query_vector = encoder.encode([query], kind="query")
            except ValueError as error:
                return {"status": "clarification_required", "reason": str(error), "results": [], "candidate_count": len(selected)}
            validate_embeddings(query_vector, rows=1)
            scores = self.index.vectors[selected] @ query_vector[0]
            minimum = CONFIG["dense_minimum_score_exclusive"]
        results = stable_rank([self.index.chunks[i] for i in selected], scores, k, minimum_score=minimum)
        return {"status": "conditional_evidence" if results else "insufficient_evidence",
                "reason": "General scoped evidence; unresolved conditions are not confirmed traveler facts" if results else "no_relevant_evidence_above_threshold",
                "results": results, "candidate_count": len(selected), "as_of": str(as_of),
                "admission_guaranteed": False}
