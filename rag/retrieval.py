"""Filter first, rank second; return evidence, never a generated legal answer."""
from __future__ import annotations

import re
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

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


def applicability(record: dict, profile: TravelerProfile, *, as_of: date) -> tuple[bool, str]:
    """Unknown scope is never universal; general results retain unresolved conditions."""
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
    def __init__(self, index, *, encoder=None):
        self.index = index
        self.encoder = encoder
        self.vectorizer = TfidfVectorizer(ngram_range=tuple(CONFIG["tfidf_ngram_range"]),
                                          lowercase=CONFIG["tfidf_lowercase"], norm="l2", dtype=np.float32)
        self.lexical = self.vectorizer.fit_transform([c["text"] for c in index.chunks])

    def search(self, query: str, profile: TravelerProfile, *, method: str = "dense", k: int = 3,
               as_of: date | None = None) -> dict:
        as_of = as_of or date.today()
        if method not in {"tfidf", "dense"}:
            raise ValueError("Unknown retrieval method")
        if not 1 <= k <= 24:
            raise ValueError("k must be between 1 and 24")
        status, reason = query_gate(query, profile)
        if status:
            return {"status": status, "reason": reason, "results": [], "candidate_count": 0}
        selected = [i for i, c in enumerate(self.index.chunks) if applicability(c["record"], profile, as_of=as_of)[0]]
        if not selected:
            return {"status": "insufficient_evidence", "reason": "no_current_applicable_evidence", "results": [], "candidate_count": 0}
        if method == "tfidf":
            query_vector = self.vectorizer.transform([query])
            scores = (self.lexical[selected] @ query_vector.T).toarray().ravel()
            minimum = CONFIG["tfidf_minimum_score_exclusive"]
        else:
            if self.encoder is None:
                raise ValueError("Dense retrieval requires the pinned E5 encoder")
            try:
                query_vector = self.encoder.encode([query], kind="query")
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
