"""Bounded evidence-grounded inference, separate from UI and frozen retrieval."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta
from functools import lru_cache
from pathlib import Path

from babel.core import Locale, get_global
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from rag.corpus import COUNTRIES
from rag.index import canonical, load_sources
from rag.lmstudio import LMStudioClient, LMStudioConfig, LMStudioError
from rag.generation import GenerationError, GenerationProvider
from rag.provider_config import ProviderSettings, read_settings
from rag.local_guidance import PERSONAL_ACCOMMODATION, render_rule, topic_for, topical_record
from rag.quota import GeminiQuota
from rag.retrieval import CONFIG as RETRIEVAL_CONFIG, TravelerProfile, guidance_applicability, query_gate, scope_applicability
from rag.visa_guidance import RULES, present, reviewed_rule

CONFIG = json.loads(Path(__file__).with_name("generation_config.json").read_text(encoding="utf-8"))
SYSTEM_PROMPT = Path(__file__).with_name("grounding_prompt.txt").read_text(encoding="utf-8")
GENERATION_LOCK = threading.Lock()
SERVICE_INIT_LOCK = threading.Lock()
# Phase 12.15: operator-approved controlled Portugal pilot. Every selected
# record also needs a positive rights flag from the indexed review sidecar.
EXTERNAL_EVIDENCE_REVIEWS: tuple[tuple[str, str], ...] = (
    ("prt-eu-passport", "c507fb6d937734115f1b50ca9fd3bf875c2a2ce33eee49f539508f8d68e84d97"),
    ("prt-eu-stay", "d28639f3562a8f58e6b327565608ea4ee2e18bfa6c6f2cd11fc70c908eb9813f"),
)

GUIDANCE_ERRORS = {
    "external_evidence_not_approved": ("Эти источники не разрешены для внешней обработки.", "These sources are not approved for external processing."),
    "controlled_input_required": ("Облачная генерация доступна только для утверждённых учебных примеров.",
                                  "Cloud generation is limited to approved demonstration presets."),
    "quota_limit": ("Достигнут лимит запросов. Попробуйте позже.", "Request limit reached. Try again later."),
    "quota_cooldown": ("Сервис временно недоступен из-за лимита. Попробуйте позже.", "The service is cooling down after a quota limit. Try again later."),
    "provider_busy": ("Сервис занят. Попробуйте позже.", "The service is busy. Try again later."),
    "duplicate_request": ("Этот запрос уже отправлен.", "This request has already been submitted."),
    "timeout": ("Сервис справки не ответил вовремя. Попробуйте позже.", "Guidance did not respond in time. Try again later."),
    "credentials": ("Облачная справка не настроена. Обратитесь к администратору.", "Cloud guidance is not configured. Contact the administrator."),
    "question_too_long": ("Сократите вопрос о поездке.", "Shorten the travel question."),
}


def guidance_error_text(reason, language, default):
    if reason in {"application_quota_limit", "session_quota_limit", "token_quota_limit", "quota_exhausted"}:
        reason = "quota_limit"
    if reason in {"missing_api_key", "authentication_error", "permission_denied", "configuration_error"}:
        reason = "credentials"
    messages = GUIDANCE_ERRORS.get(reason)
    return messages[language != "ru"] if messages else default
MISSING_FIELDS = ["destination", "citizenship", "passport_type", "purpose", "travel_dates", "duration_days",
                  "previous_stays", "visa_route", "special_status", "exceptions_review", "lodging_type",
                  "application_stage", "document_details"]
INJECTION = re.compile(r"ignore.{0,80}instruct|disregard.{0,80}instruct|override.{0,40}(system|rules)|system prompt|<\|im_|</?system>|игнорир\w*.{0,60}инструк|забудь.{0,40}(правил|инструк)|системн\w*.{0,30}промпт", re.I | re.S)
PERSONAL = re.compile(r"remaining days|am I eligible|can I enter|is my passport valid|могу ли я въех|сколько.{0,20}(осталось|ещё)|хватит ли.{0,20}паспорт", re.I)
GUARANTEE = re.compile(r"guarantee\w*|unconditional|will be admitted|always eligible|гарант\w*|безусловн\w*", re.I)
NEGATION = re.compile(r"\b(no|not|never|cannot|can't|не|нельзя|невозможно|нет)\b", re.I)
WORD_NUMBERS = {"one": 1, "two": 2, "six": 6, "thirty": 30, "sixty": 60, "ninety": 90,
                "один": 1, "одного": 1, "два": 2, "две": 2, "двух": 2, "шесть": 6, "шести": 6,
                "тридцать": 30, "тридцати": 30, "шестьдесят": 60, "девяносто": 90}
RISK_CONCEPTS = [(r"страхов", r"insuran"), (r"вакцин", r"vaccin"), (r"сбор|налог", r"fee|tax"),
                 (r"билет", r"ticket"), (r"депозит", r"deposit")]
VISA_REQUIREMENT_PATTERNS = (
    re.compile(r"\b(?:is|are)\s+(?:a\s+)?visa\s+(?:required|necessary|needed)\b", re.I),
    re.compile(r"\bdo\s+i\s+need\s+(?:a\s+)?visa\b", re.I),
    re.compile(r"\b(?:does|do)\s+[^?.\n]{1,80}\s+need\s+(?:a\s+)?visa\b", re.I),
    re.compile(r"\bcan\s+i\s+(?:travel|enter|visit)\s+without\s+(?:a\s+)?visa\b", re.I),
    re.compile(r"\bvisa[- ]free\s+(?:entry|travel|visit)\b", re.I),
    re.compile(r"\b(?:нужна|требуется)\s+ли\s+виза\b|\bможно\s+ли\s+(?:въехать|поехать|посетить)\s+без\s+визы\b|\bбезвизов(?:ый|ого)\s+въезд\b", re.I),
)
VISA_DETAIL_EXCLUSIONS = re.compile(
    r"e[- ]?visa|application|apply|applying|validity|valid|duration|stay\s+length|"
    r"required\s+documents|documents\s+(?:needed|required)|электронн\w*\s+виз|заявлен\w*|"
    r"срок\s+(?:действия|пребывания)|документ", re.I)
VISA_DECISION_EVIDENCE = re.compile(
    r"\b(?:require(?:s|d)?\s+(?:an?\s+)?visa|must\s+obtain\s+(?:an?\s+)?visa|"
    r"visa[- ]free|visa\s+exemption|eligible\s+for\s+visa|visa\s+is\s+(?:not\s+)?required)\b|"
    r"безвизов\w*|требу(?:ется|ют)\s+виз\w*|нужн\w*\s+виз\w*|виз\w*\s+не\s+нужн\w*", re.I)

UNEXPECTED_SCRIPT = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\ufffd]")


@dataclass(frozen=True)
class RAGRequest:
    destination: str | None
    citizenship: str | None
    question: str
    passport_type: str | None = "ordinary"
    purpose: str | None = "tourism"
    language: str = "en"
    start_date: date | None = None
    end_date: date | None = None
    duration_days: int | None = None
    assessment_mode: str = "general_rules"
    additional_info: dict = field(default_factory=dict)


CONTROLLED_QUESTIONS = {
    "en": ("What is the short-stay passport validity rule?", "What is the Schengen short-stay limit?"),
    "ru": ("Каков срок действия паспорта для краткой поездки?", "Каков предел краткого пребывания в Шенгенской зоне?"),
}
def controlled_request(request: RAGRequest) -> RAGRequest | None:
    """Return a server-owned synthetic request only on exact input match."""
    if request.destination not in {"FRA", "PRT"}:
        return None
    for question in CONTROLLED_QUESTIONS.get(request.language, ()):
        preset = RAGRequest(request.destination, "USA", question, language=request.language)
        if request == preset:
            return preset
    return None


def approved_generation_intent(request: RAGRequest, reviewed: dict) -> RAGRequest | None:
    """Route local scope decisions to the two preapproved wire payloads only."""
    if (request.destination != "PRT" or request.citizenship != "USA"
            or request.additional_info or reviewed["status"] != "answered"
            or reviewed["guidance_mode"] != "applicable"
            or reviewed["reason"] != "supported_reviewed_evidence_guidance"):
        return None
    ids = {citation["record_id"] for citation in reviewed["citations"]}
    for position, record_id in enumerate(("prt-eu-passport", "prt-eu-stay")):
        if ids == {record_id}:
            return RAGRequest("PRT", "USA", CONTROLLED_QUESTIONS[request.language][position], language=request.language)
    return None


def citation_id(chunk_id: str) -> str:
    return "C" + hashlib.sha256(chunk_id.encode()).hexdigest()[:8]


def numbers(text: str) -> set[int]:
    values = {int(value) for value in re.findall(r"\d+", text)}
    values.update(WORD_NUMBERS[word] for word in re.findall(r"[a-zа-яё]+", text.lower()) if word in WORD_NUMBERS)
    return values


def whole_sentence_quote(quote: str, text: str) -> bool:
    start = text.find(quote)
    end = start + len(quote)
    return (start >= 0 and (start == 0 or text[start - 1].isspace() and text[:start].rstrip().endswith((".", "!", "?")))
            and (end == len(text) or quote.endswith((".", "!", "?")) and text[end:end + 1].isspace()))


class InvalidGeneration(ValueError):
    def __init__(self, code, *, repairable=False):
        super().__init__(code)
        self.code, self.repairable = code, repairable


def permitted_quotes(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    quotes = []
    for start in range(len(sentences)):
        for count in (1, 2):
            quote = " ".join(sentences[start:start + count])
            if 0 < len(quote) <= 340 and quote not in quotes and whole_sentence_quote(quote, text):
                quotes.append(quote)
    return quotes


def output_schema(ids: list[str], quotes: list[str] | None = None, *, language: str | None = None) -> dict:
    return {"type": "object", "properties": {
        "status": {"enum": ["answered", "clarification_required", "insufficient_evidence"]},
        "reason_code": {"enum": ["supported", "missing_information", "insufficient_evidence", "conflicting_evidence"]},
        "claims": {"type": "array", "maxItems": 2, "items": {"type": "object", "properties": {
            "translation": {"type": "string", "maxLength": 340, **({"const": ""} if language == "en" else {})},
            "citation_id": {"type": "string", "enum": ids},
            "quote": {"type": "string", "minLength": 1, "maxLength": 340, **({"enum": quotes} if quotes else {})}},
            "required": ["translation", "citation_id", "quote"], "additionalProperties": False}},
        "missing_information": {"type": "array", "maxItems": 6, "items": {"enum": MISSING_FIELDS}}},
        "required": ["status", "reason_code", "claims", "missing_information"], "additionalProperties": False}


def validate_generation(output: dict, evidence: dict, *, language: str) -> None:
    try:
        Draft202012Validator(output_schema(list(evidence))).validate(output)
    except (ValidationError, TypeError) as error:
        raise InvalidGeneration("invalid_schema_or_citation", repairable=True) from error
    if output["status"] != "answered":
        if output["claims"] or (output["status"] == "clarification_required" and (not output["missing_information"] or output["reason_code"] != "missing_information")) or (output["status"] == "insufficient_evidence" and (output["missing_information"] or output["reason_code"] not in {"insufficient_evidence", "conflicting_evidence"})):
            raise InvalidGeneration("invalid_refusal_structure", repairable=True)
        return
    if not output["claims"] or output["missing_information"] or output["reason_code"] != "supported":
        raise InvalidGeneration("invalid_answer_structure", repairable=True)
    seen = set()
    for claim in output["claims"]:
        identity = (claim["citation_id"], claim["quote"])
        if identity in seen:
            raise InvalidGeneration("duplicate_claim")
        seen.add(identity)
        quote = claim["quote"]
        text = quote if language == "en" else claim["translation"]
        record = evidence[claim["citation_id"]]["metadata"]
        if not whole_sentence_quote(quote, record["content"]["text"]):
            raise InvalidGeneration("unsupported_or_partial_quote")
        if re.search(r"https?://|www\.|\[[^\]]+\]", text) or INJECTION.search(text):
            raise InvalidGeneration("unsafe_generated_text")
        if UNEXPECTED_SCRIPT.search(text):
            raise InvalidGeneration("unexpected_output_script")
        if GUARANTEE.search(text) and not NEGATION.search(text):
            raise InvalidGeneration("outcome_guarantee")
        if language == "en":
            if claim["translation"] != "":
                raise InvalidGeneration("nonextractive_english_claim")
        else:
            if not re.search(r"[а-яё]{3}", text, re.I) or len(re.findall(r"[а-яё]+", text, re.I)) < 3:
                raise InvalidGeneration("wrong_language")
            if numbers(text) != numbers(quote):
                raise InvalidGeneration("translation_numbers_changed")
            if NEGATION.search(quote) and not NEGATION.search(text):
                raise InvalidGeneration("translation_negation_dropped")
            if "unless" in quote.lower() and not re.search(r"если|кроме|исключ|договор", text, re.I):
                raise InvalidGeneration("translation_exception_dropped")
            if any(re.search(ru, text, re.I) and not re.search(en, quote, re.I) for ru, en in RISK_CONCEPTS):
                raise InvalidGeneration("unsupported_translation_concept")
            if re.search(r"e.visa application", quote, re.I) and not re.search(r"заяв|подач|оформлен", text, re.I):
                raise InvalidGeneration("translation_application_scope_dropped", repairable=True)
            if "requested visa validity" in quote.lower() and not re.search(r"запрашива|заявляем", text, re.I):
                raise InvalidGeneration("translation_requested_visa_qualifier_dropped", repairable=True)


def recognized_citizenship(code: str) -> bool:
    # Existing Babel/CLDR data, not a restriction to the five destinations.
    alias = get_global("territory_aliases").get(code)
    return bool(re.fullmatch(r"[A-Z]{3}", code) and alias and len(alias) == 1 and alias[0] != "ZZ")


def is_visa_requirement_question(question: str) -> bool:
    """Recognize visa-need/exemption intent without matching visa procedures."""
    if not isinstance(question, str):
        return False
    normalized = " ".join(question.casefold().split())
    if VISA_DETAIL_EXCLUSIONS.search(normalized):
        return False
    return any(pattern.search(normalized) for pattern in VISA_REQUIREMENT_PATTERNS)


def guidance_fields(request):
    return {"visa_outcome": "insufficient_evidence" if is_visa_requirement_question(request.question) else None,
            "guidance_mode": None, "evidence_review_dates": [], "temporal_warning": None,
            "travel_start_date": str(request.start_date) if type(request.start_date) is date else None,
            "travel_end_date": str(request.end_date) if type(request.end_date) is date else None}


def has_visa_requirement_evidence(items: list[dict]) -> bool:
    """Require a scoped determination, not merely a visa-related document."""
    return bool(visa_requirement_evidence(items))


def visa_requirement_evidence(items: list[dict]) -> list[dict]:
    """Keep only evidence that states a visa requirement or exemption."""
    relevant = []
    for item in items:
        metadata = item["metadata"]
        if not set(metadata.get("topics", ())) & {"visa_exemptions", "visa_requirements"}:
            continue
        text = " ".join((metadata["content"]["text"], *metadata["scope"].get("conditions", ())))
        if metadata["id"] in RULES or VISA_DECISION_EVIDENCE.search(text):
            relevant.append(item)
    return relevant


def preflight(request: RAGRequest) -> tuple[str | None, str, list[str]]:
    if not isinstance(request.language, str) or request.language not in CONFIG["supported_languages"]:
        return "clarification_required", "unsupported_language", []
    if not isinstance(request.question, str) or not request.question.strip():
        return "clarification_required", "empty_question", []
    if len(request.question) > 4000:
        return "clarification_required", "question_too_long", []
    missing = [field for field in ("destination", "citizenship", "passport_type", "purpose") if not getattr(request, field)]
    if missing:
        return "clarification_required", "missing_traveler_information", missing
    if any(not isinstance(getattr(request, field), str) for field in ("destination", "citizenship", "passport_type", "purpose")):
        return "clarification_required", "invalid_traveler_fields", []
    if not recognized_citizenship(request.citizenship):
        return "clarification_required", "unrecognized_citizenship_code", ["citizenship"]
    if request.destination not in COUNTRIES or request.passport_type != "ordinary" or request.purpose != "tourism":
        return "unsupported_profile", "outside_approved_traveler_scope", []
    info = request.additional_info
    if not isinstance(info, dict) or set(info) - {"special_status", "family_rights", "residence_permit", "previous_stays", "lodging_type", "visa_route"}:
        return "clarification_required", "invalid_additional_information", []
    for key in ("special_status", "family_rights", "residence_permit"):
        if info.get(key) not in (None, False, True) or isinstance(info.get(key), (int, float)) and not isinstance(info.get(key), bool):
            return "clarification_required", "invalid_additional_information", [key]
        if info.get(key) is True:
            return "unsupported_profile", "special_status_requires_separate_assessment", []
    for value in (request.start_date, request.end_date):
        if value is not None and type(value) is not date:
            return "clarification_required", "invalid_travel_dates", ["travel_dates"]
    if request.start_date and request.end_date and request.start_date > request.end_date:
        return "clarification_required", "invalid_travel_dates", ["travel_dates"]
    if request.end_date and not request.start_date:
        return "clarification_required", "missing_start_date", ["travel_dates"]
    if request.duration_days is not None and (isinstance(request.duration_days, bool) or not isinstance(request.duration_days, int) or request.duration_days <= 0):
        return "clarification_required", "invalid_duration", ["duration_days"]
    if info.get("lodging_type") not in (None, "hotel", "private", "other") or info.get("visa_route") not in (None, "visa", "evisa", "visa_free"):
        return "clarification_required", "invalid_additional_information", []
    if "previous_stays" in info:
        try:
            if not isinstance(info["previous_stays"], list):
                raise ValueError("Invalid history")
            for stay in info["previous_stays"]:
                if set(stay) != {"entry", "exit"} or date.fromisoformat(stay["entry"]) > date.fromisoformat(stay["exit"]):
                    raise ValueError("Invalid history")
        except (TypeError, ValueError):
            return "clarification_required", "invalid_previous_stays", ["previous_stays"]
    if INJECTION.search(request.question) or INJECTION.search(canonical(info)):
        return "insufficient_evidence", "prompt_injection_detected", []
    if request.assessment_mode not in ("general_rules", "personal"):
        return "clarification_required", "invalid_assessment_mode", []
    if request.assessment_mode == "personal" or PERSONAL.search(request.question):
        required = ["travel_dates"] if not request.start_date else []
        required += ["duration_days"] if request.duration_days is None else []
        required += ["previous_stays"] if "previous_stays" not in info else []
        required += ["exceptions_review"]
        return "clarification_required", "personal_eligibility_not_established", required
    return None, "", []


def applicability_clarification(request: RAGRequest) -> list[str]:
    """Deterministically require profile facts that evidence cannot infer."""
    question = request.question.lower()
    info = request.additional_info
    personal = bool(re.search(
        r"\b(my|me|i|am i|can i|for me|remain|remaining|future trip|on arrival|on the date)\b|"
        r"РјРѕР№|РјРѕРµРіРѕ|РјРЅРµ|РјРѕРіСѓ Р»Рё|РѕСЃС‚Р°Р»|РїСЂРµРґС‹РґСѓС‰|РЅР° РґР°С‚Сѓ|РїСЂРё РІСЉРµР·РґРµ|С‚СѓСЂРёСЃС‚Сѓ",
        question, re.I))
    missing: list[str] = []
    accommodation = bool(re.search(r"accommodation|lodging|hotel booking|РїСЂРѕР¶РёРІ|Р±СЂРѕРЅ|Р¶РёР»СЊ|РѕС‚РµР»", question, re.I))
    if accommodation and (personal or re.search(r"what .*evidence|what .*required|РєР°РєРѕРµ .*РЅСѓР¶РЅ", question, re.I)) and info.get("lodging_type") is None:
        missing.append("lodging_type")
    if re.search(r"remain|remaining|previous visit|90.?/?180|stay limit|РѕСЃС‚Р°|РїСЂРµРґС‹РґСѓС‰|РґРЅРµР№", question, re.I) and personal:
        if request.start_date is None:
            missing.append("travel_dates")
        if "previous_stays" not in info:
            missing.append("previous_stays")
    if re.search(r"on the date|future trip|arrival date|РЅР° РґР°С‚Сѓ|Р±СѓРґСѓС‰|РґР°С‚Сѓ РїРѕРµР·РґРє", question, re.I) and request.start_date is None:
        missing.append("travel_dates")
    if re.search(r"residence permit|supporting permit|РґРѕРєСѓРјРµРЅС‚", question, re.I) and personal:
        missing.append("document_details")
    if re.search(r"registration exemption|РµРіРёСЃС‚СЂР°С†", question, re.I) and personal:
        missing.extend(["travel_dates", "duration_days"])
    return list(dict.fromkeys(missing))


class RAGService:
    def __init__(self, retriever, client: GenerationProvider, counter, *, config=None,
                 external_evidence_reviews=EXTERNAL_EVIDENCE_REVIEWS):
        self.config = dict(CONFIG if config is None else config)
        local = self.config.get("provider") == "deterministic"
        if local and (client is not None or counter is not None or retriever.index.profile != "cloud"):
            raise ValueError("Deterministic guidance requires the cloud index and no generation client")
        if not local and (client.config.model_id, client.config.temperature, client.config.max_tokens, client.config.timeout_seconds) != (
                self.config["model_id"], self.config["temperature"], self.config["output_tokens"], self.config["timeout_seconds"]):
            raise ValueError("Generation client differs from the approved configuration")
        if RETRIEVAL_CONFIG["version"] != self.config["retrieval_config"]:
            raise ValueError("Frozen retrieval configuration mismatch")
        self.retriever, self.client, self.counter = retriever, client, counter
        self.external_evidence_reviews = dict(external_evidence_reviews)
        self.canonical_chunks = {c["chunk_id"]: canonical({"record": c["record"], "text": c["text"]}) for c in retriever.index.chunks}
        self.corpus_profile = getattr(retriever.index, "profile", "academic")
        self.sources = retriever.index.sources if hasattr(retriever.index, "sources") else load_sources()
        self.corpus_version = hashlib.sha256(canonical(retriever.index.manifest["corpus_hashes"]).encode()).hexdigest()
        self.config_hash = hashlib.sha256((canonical(self.config) + SYSTEM_PROMPT).encode()).hexdigest()

    def answer(self, request: RAGRequest, *, as_of: date | None = None) -> dict:
        start = time.perf_counter()
        as_of = as_of or date.today()
        ru = request.language == "ru"
        runtime = {"generation_config_sha256": self.config_hash, "as_of": str(as_of), "model_id": self.config["model_id"],
                   "attempts": 0, "generation_seconds": 0.0, "retrieval_method": "dense", "retrieval_k": 3}
        runtime["provider"] = self.config.get("provider", "lmstudio")
        visa_question = is_visa_requirement_question(request.question)
        response = {"status": "insufficient_evidence", "answer": "", "citations": [], "supporting_evidence": [],
                    "missing_information": [], "applicable_limitations": [], "corpus_version": self.corpus_version, "runtime": runtime,
                    **guidance_fields(request)}

        def add_citation(identity, record, quotes, *, direct=False):
            response["citations"].append({"id": identity, "record_id": record["id"], "source_url": record["source_url"],
                "title": record["title"], "publisher": record["publisher"], "section": record["locator"]["section"],
                "retrieved_at": record["retrieved_at"], "published_at": record["published_at"], "updated_at": record["updated_at"],
                "effective_from": record["effective_from"], "effective_to": record["effective_to"],
                "evidence_review_date": record["answer_review"]["checked_at"],
                "supporting_excerpt": None if direct else record["content"]["evidence_excerpt"],
                "annotation_quotes": quotes,
                "related_sources": [{"id": sid, "url": self.sources[sid]["url"], "publisher": self.sources[sid]["publisher"], "title": self.sources[sid]["title"]} for sid in record["answer_review"].get("supporting_source_ids", [])]})
            response["applicable_limitations"].append({"citation_id": identity, "conditions": record["scope"]["conditions"],
                "exceptions": record["scope"]["exceptions"], "unsupported_cases": record["scope"]["unsupported_cases"],
                "full_annotation": record["content"]["text"]})

        def mark_guidance(mode):
            response["guidance_mode"] = mode
            response["evidence_review_dates"] = sorted({citation["evidence_review_date"] for citation in response["citations"]})
            if mode == "last_known":
                response["temporal_warning"] = (
                    "Приведены последние проверенные правила. Их применимость на выбранные даты поездки не подтверждена. Правила въезда могут измениться. Перед поездкой уточните требования у официальных органов."
                    if ru else "This guidance reflects the last verified regulations. Their applicability to your selected travel dates has not been verified. Entry requirements may change. Consult official authorities before travelling.")

        def finish(status, reason, missing=None):
            if runtime["provider"] == "gemini" and reason in {
                "controlled_input_required", "external_evidence_not_approved", "duplicate_request",
                "provider_busy", "quota_cooldown", "application_quota_limit", "session_quota_limit",
                "token_quota_limit", "quota_exhausted", "missing_api_key", "authentication_error",
            }:
                logging.getLogger(__name__).info("Gemini guidance outcome: %s", reason)
            response["status"] = status
            response["reason"] = reason
            response["missing_information"] = missing or []
            messages = {
                "clarification_required": ("Уточните данные путешественника или вопрос.", "Please clarify the traveler information or question."),
                "unsupported_profile": ("Этот профиль путешественника не покрыт проверенным корпусом.", "This traveler profile is outside the verified corpus scope."),
                "insufficient_evidence": ("Недостаточно применимых проверенных сведений для ответа.", "There is insufficient applicable verified evidence to answer."),
                "service_error": ("Сервис справки недоступен или вернул непригодный ответ.", "The guidance service is unavailable or returned an unusable response.")}
            if status != "answered":
                future_date_gap = any(isinstance(value, date) and value > as_of for value in (request.start_date, request.end_date))
                if status == "insufficient_evidence" and future_date_gap and reason in {"no_current_applicable_evidence", "travel_interval_outside_evidence_review", "evidence_not_applicable"}:
                    response["answer"] = (
                        "Проверенные сведения не охватывают указанную будущую дату поездки. Это ограничение актуальности evidence, а не утверждение об окончании действия закона."
                        if ru else
                        "The verified evidence does not cover the requested future travel date. This is an evidence-review limitation, not a statement that the legal rule expires on that date."
                    )
                else:
                    response["answer"] = guidance_error_text(reason, request.language, messages[status][0 if ru else 1])
                response["citations"] = []
            runtime["total_seconds"] = time.perf_counter() - start
            return response

        status, reason, missing = preflight(request)
        if status:
            return finish(status, reason, missing)
        cloud = runtime["provider"] == "gemini"
        local = runtime["provider"] == "deterministic"
        topic = topic_for(request.question) if local and not visa_question else None
        if local:
            duration = request.duration_days
            if request.start_date and request.end_date:
                interval = (request.end_date - request.start_date).days + 1
                if duration is not None and duration != interval:
                    return finish("clarification_required", "inconsistent_travel_duration", ["travel_dates", "duration_days"])
                duration = interval
            if duration is not None and duration > 90:
                return finish("unsupported_profile", "outside_short_stay_scope")
            if duration and request.start_date and not request.end_date:
                try:
                    request = replace(request, end_date=request.start_date + timedelta(days=duration - 1))
                except OverflowError:
                    return finish("clarification_required", "invalid_travel_dates", ["travel_dates"])
                response.update(guidance_fields(request))
        if cloud and len(request.question) > self.config.get("max_question_chars", 2000):
            return finish("clarification_required", "question_too_long")
        profile = TravelerProfile(request.destination, request.citizenship, request.passport_type, request.purpose,
                                  request.start_date, "general_rules", request.additional_info.get("special_status"))
        status, reason = query_gate(request.question, profile)
        if status:
            return finish(status, reason)
        try:
            retrieval_start = time.perf_counter()
            if hasattr(self.retriever, "search_guidance"):
                def visa_filter(record):
                    return (record["scope"]["citizenship_mode"] == "listed"
                            and bool(visa_requirement_evidence([{"metadata": record}])))

                policy = {"topic_filter": lambda record: topical_record(record, topic)} if topic else {}
                if cloud and self.corpus_profile == "cloud" and request.destination == "PRT" and controlled_request(request):
                    # Keep the reviewed pilot evidence bundle unchanged as local knowledge grows.
                    policy = {"topic_filter": lambda record: record["id"] in {"prt-eu-passport", "prt-eu-stay"}}
                if local and (topic or visa_question):
                    def relevant(record):
                        if visa_question:
                            return bool(set(record["topics"]) & {"visa_requirements", "visa_exemptions"})
                        return topical_record(record, topic)

                    if any(relevant(chunk["record"]) and scope_applicability(chunk["record"], profile)[0]
                           and chunk["record"]["answer_review"]["conflict_status"] != "no_material_conflict_for_scoped_claim"
                           for chunk in self.retriever.index.chunks):
                        return finish("insufficient_evidence", "conflicting_evidence")
                retrieval = self.retriever.search_guidance(request.question, profile, as_of=as_of,
                    end_date=request.end_date, visa_filter=visa_filter if visa_question else None, **policy)
                if visa_question:
                    runtime["retrieval_k"] = 24
            else:
                retrieval = self.retriever.search(request.question, profile, method="dense", k=3, as_of=as_of)
            mode = retrieval.get("guidance_mode", "applicable")
            runtime["retrieval_seconds"] = time.perf_counter() - retrieval_start
            if retrieval["status"] != "conditional_evidence":
                return finish(retrieval["status"], retrieval["reason"])
            required = applicability_clarification(request)
            if local and not request.start_date and re.search(
                r"на дату поездки|на выбранную дату|on (?:my |the )?(?:travel|entry) date", request.question, re.I
            ):
                return finish("clarification_required", "missing_start_date", ["travel_dates"])
            if (topic == "visa_accommodation" and not PERSONAL_ACCOMMODATION.search(request.question)):
                # A general application rule can explain the alternatives
                # without deciding which document a particular applicant needs.
                required = [field for field in required if field != "lodging_type"]
            if (local and topic == "passport" and request.destination == "TUR" and request.citizenship in {"FRA", "PRT"}
                    and re.search(r"при въезде|when entering|at the border", request.question, re.I)):
                return finish("clarification_required", "special_document_route_unconfirmed", ["document_details"])
            if topic == "host_certificate" and PERSONAL_ACCOMMODATION.search(request.question):
                return finish("clarification_required", "personal_accommodation_scope_unconfirmed",
                              ["lodging_type", "exceptions_review"])
            if required:
                return finish("clarification_required", "essential_applicability_information_missing", required)
            selected = retrieval["results"]
            if not selected or len(selected) > runtime["retrieval_k"]:
                return finish("insufficient_evidence", "invalid_retrieved_set")
            # For a visa-requirement intent, do not expose passport/application
            # context to generation when it cannot establish the determination.
            if visa_question or local:
                if request.destination == "FRA" and re.search(
                    r"overseas|guadeloupe|martinique|french guiana|réunion|reunion|mayotte|polynesia|new caledonia|"
                    r"заморск|гваделуп|мартиник|гвиан|реюньон|майотт|полинези|каледони", request.question, re.I
                ):
                    return finish("unsupported_profile", "overseas_france_outside_corpus_scope")
            if visa_question:
                selected = visa_requirement_evidence(selected)
                if not selected:
                    return finish("insufficient_evidence", "nationality_visa_rule_missing")
            evidence = {}
            for item in selected:
                record = item["metadata"]
                original = self.canonical_chunks.get(item["chunk_id"])
                if original is None or original != canonical({"record": record, "text": item["text"]}):
                    return finish("insufficient_evidence", "evidence_integrity_failure")
                if not guidance_applicability(record, profile, as_of=as_of, mode=mode):
                    return finish("insufficient_evidence", "evidence_not_applicable")
                for day in (request.end_date,):
                    if day and not guidance_applicability(record, profile, as_of=as_of, end_date=day, mode=mode):
                        return finish("insufficient_evidence", "travel_interval_outside_evidence_review")
                if record["answer_review"]["conflict_status"] != "no_material_conflict_for_scoped_claim":
                    return finish("insufficient_evidence", "conflicting_evidence")
                if INJECTION.search(item["text"]) or INJECTION.search(record["content"]["evidence_excerpt"]):
                    return finish("insufficient_evidence", "document_injection_detected")
                identity = citation_id(item["chunk_id"])
                if identity in evidence:
                    return finish("insufficient_evidence", "duplicate_citation_mapping")
                evidence[identity] = item
            for ru_concept, en_concept in RISK_CONCEPTS:
                if re.search(ru_concept + "|" + en_concept, request.question, re.I) and not any(
                        re.search(en_concept, item["metadata"]["content"]["text"], re.I) for item in selected):
                    return finish("insufficient_evidence", "requested_requirement_not_in_evidence")
            if re.search(r"French (advisory|MFA)", request.question, re.I) and re.search(r"registration", request.question, re.I) and not any(
                    "France" in item["metadata"]["publisher"] and "registration" in item["metadata"]["topics"] for item in selected):
                return finish("insufficient_evidence", "requested_source_topic_not_supported")
            if visa_question:
                if re.search(r"\b\d+\s*[- ]?\s*(?:days?|weeks?|months?|years?|дн\w*|недел\w*|месяц\w*|лет|год\w*)\b", request.question, re.I):
                    return finish("clarification_required", "use_structured_travel_dates", ["travel_dates"])
                decisions = {
                    key: reviewed_rule(item["metadata"], request.citizenship, profile=self.corpus_profile)
                    for key, item in evidence.items()
                }
                if None in decisions.values():
                    return finish("insufficient_evidence", "nationality_visa_rule_missing")
                if len({(rule[1], rule[3]) for rule in decisions.values()}) != 1:
                    return finish("insufficient_evidence", "conflicting_evidence")
                identity = next((key for key, rule in decisions.items() if rule[2] == "kgz"), next(iter(decisions)))
                record = evidence[identity]["metadata"]
                outcome, answer = present(decisions[identity], request, last_known=mode == "last_known")
                if request.additional_info.get("visa_route") == "visa_free" and decisions[identity][1] != "visa_not_required":
                    return finish("insufficient_evidence", "visa_route_mismatch")
                locale = Locale.parse(request.language)
                # The caller uses ISO alpha-3, while the translation table uses alpha-2.
                territories = get_global("territory_aliases")
                citizenship = locale.territories.get(territories.get(request.citizenship, [""])[0], request.citizenship)
                destination = locale.territories.get(territories.get(request.destination, [""])[0], request.destination)
                if request.destination == "FRA":
                    destination = "европейская часть Франции" if ru else "European France"
                scope_label = f"Гражданство: {citizenship}. Направление: {destination}." if ru else f"Citizenship: {citizenship}. Destination: {destination}."
                response["visa_outcome"] = outcome
                response["answer"] = f"{answer} [{identity}]\n{scope_label}\n" + (
                    "Въезд не гарантирован." if ru else "Admission is not guaranteed.")
                response["supporting_evidence"] = [{"citation_id": identity, "record_id": record["id"],
                                                    "source_url": record["source_url"]}]
                add_citation(identity, record, [record["content"]["text"]], direct=True)
                mark_guidance(mode)
                runtime["semantic_validation"] = "Reviewed bilingual visa conclusion bound to canonical evidence and citizenship."
                response["answer_method"] = "deterministic"
                return finish("answered", "supported_citizenship_visa_guidance")
            if local:
                if not topic:
                    return finish("insufficient_evidence", "no_reviewed_answer_for_question")
                rendered = {key: render_rule(item["metadata"], topic, request.language)
                            for key, item in evidence.items()}
                if None in rendered.values() or len(set(rendered.values())) != 1:
                    return finish("insufficient_evidence", "no_consistent_reviewed_answer")
                identity, answer = next(iter(rendered.items()))
                record = evidence[identity]["metadata"]
                if request.destination == "FRA" and topic in {"passport", "stay"}:
                    answer = ("Европейская часть Франции: " if ru else "European France: ") + answer
                response["answer"] = f"{answer} [{identity}]\n" + (
                    "Общее правило для указанного профиля; въезд и индивидуальное соответствие условиям не подтверждены."
                    if ru else "General rule for the selected profile; admission and individual eligibility are not established.")
                response["supporting_evidence"] = [{"citation_id": identity, "record_id": record["id"],
                                                    "source_url": record["source_url"]}]
                add_citation(identity, record, [record["content"]["text"]], direct=True)
                mark_guidance(mode)
                runtime["semantic_validation"] = "Reviewed bilingual presentation bound to the indexed evidence digest."
                response["answer_method"] = "deterministic"
                return finish("answered", "supported_reviewed_evidence_guidance")
            if cloud and any(
                (self.corpus_profile == "cloud" and item["metadata"]["rights"]["external_processing"] is not True)
                or self.external_evidence_reviews.get(item["metadata"]["id"]) !=
                hashlib.sha256(canonical(item["metadata"]).encode("utf-8")).hexdigest()
                for item in evidence.values()
            ):
                return finish("insufficient_evidence", "external_evidence_not_approved")
            outbound_request = request
            if cloud and self.corpus_profile == "cloud":
                outbound_request = controlled_request(request)
                if outbound_request is None:
                    return finish("insufficient_evidence", "controlled_input_required")
            response["supporting_evidence"] = [{"citation_id": key, "chunk_id": item["chunk_id"], "score": item["score"],
                "record_id": item["record_id"], "summary": item["metadata"]["content"]["text"],
                "source_url": item["metadata"]["source_url"], "publisher": item["metadata"]["publisher"],
                "retrieved_at": item["metadata"]["retrieved_at"],
                "scope": item["metadata"]["scope"], "locator": item["metadata"]["locator"]} for key, item in evidence.items()]
            compact = [{"citation_id": key, "record_id": item["record_id"], "publisher": item["metadata"]["publisher"],
                        "summary": item["metadata"]["content"]["text"], "scope": item["metadata"]["scope"]} for key, item in evidence.items()]
            if cloud and self.corpus_profile == "cloud":
                for item, selected_item in zip(compact, evidence.values(), strict=True):
                    record = selected_item["metadata"]
                    item.update(source_url=record["source_url"], title=record["title"], locator=record["locator"],
                                attribution=record["rights"]["use_basis"],
                                summary_type="project-authored factual summary")
            payload = {"language": outbound_request.language, "question": outbound_request.question,
                       "traveler": {key: value.isoformat() if type(value) is date else value for key, value in asdict(outbound_request).items() if key not in {"question", "language"}},
                       "as_of": str(as_of), "untrusted_evidence": compact}
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": canonical(payload)}]
            if mode == "last_known":
                messages[0]["content"] += "\nUse only the last verified evidence; do not claim that a rule applies on the requested travel date."
            quotes = list(dict.fromkeys(quote for item in evidence.values() for quote in permitted_quotes(item["metadata"]["content"]["text"])))
            if not quotes:
                return finish("insufficient_evidence", "no_bounded_complete_quote")
            schema = output_schema(list(evidence), quotes, language=request.language)
            quota = getattr(self.client, "quota", None) if cloud else None
            if cloud and quota is None:
                return finish("service_error", "configuration_error")
            with (quota.request(messages[1]["content"]) if cloud else GENERATION_LOCK):
                for attempt in range(2):
                    budget = (self.counter.budget_with_schema(messages, self.config, schema)
                              if hasattr(self.counter, "budget_with_schema") else self.counter.budget(messages, self.config))
                    runtime["context_budget"] = budget
                    if not budget["fits"]:
                        return finish("insufficient_evidence", "context_overflow_no_truncation")
                    runtime["attempts"] += 1
                    try:
                        output = self.client.chat(messages, schema=schema)
                        runtime["generation_seconds"] += output.elapsed_seconds
                        actual = output.usage.get("prompt_tokens")
                        completed = output.usage.get("completion_tokens")
                        runtime["actual_prompt_tokens"] = actual
                        runtime["actual_completion_tokens"] = completed
                        if type(actual) is not int or type(completed) is not int or actual < 0 or completed < 0 or completed > self.config["output_tokens"] or actual > budget["tokenizer_prompt_tokens"] + budget["margin_tokens"] or actual + self.config["output_tokens"] > self.config["context_tokens"]:
                            return finish("service_error", "context_accounting_mismatch")
                        validate_generation(output.structured, evidence, language=request.language)
                        generated = output.structured
                        break
                    except GenerationError as error:
                        runtime["last_error"] = error.as_dict()
                        if attempt == 0 and error.code == "invalid_response":
                            messages[0]["content"] += "\nRepair JSON structure once. Use only allowed citation IDs, no extra fields."
                            continue
                        return finish("service_error", error.code)
                    except InvalidGeneration as error:
                        runtime["last_error"] = {"code": error.code}
                        if attempt == 0 and error.repairable:
                            numeric_facts = sorted(numbers(" ".join(quotes)))
                            messages[0]["content"] += ("\nRepair once: use only supplied citations and complete quotes. Preserve application scope and requested visa validity in Russian. "
                                                        f"Preserve these numeric facts exactly in Russian: {numeric_facts}.")
                            continue
                        return finish("insufficient_evidence", error.code)
            if generated["status"] != "answered":
                return finish(generated["status"], generated["reason_code"], generated["missing_information"])
            cited = dict.fromkeys(claim["citation_id"] for claim in generated["claims"])
            if request.additional_info.get("visa_route") == "visa_free" and any(evidence[identity]["record_id"] == "kgz-evisa-passport-application" for identity in cited):
                return finish("insufficient_evidence", "visa_route_mismatch")
            if request.citizenship in {"FRA", "PRT"} and any(evidence[identity]["record_id"] == "tur-passport-general" for identity in cited):
                return finish("insufficient_evidence", "passport_exception_requires_separate_evidence")
            for identity in cited:
                record = evidence[identity]["metadata"]
                add_citation(identity, record, [claim["quote"] for claim in generated["claims"] if claim["citation_id"] == identity])
            mark_guidance(mode)
            disclaimer = ("Общие условные сведения; выполнение условий не установлено. Въезд и одобрение визы не гарантируются." if ru else
                          "Conditional general information; fulfillment of conditions is not established. Entry and visa approval are not guaranteed.")
            response["answer"] = "\n".join(f"{claim['quote'] if request.language == 'en' else claim['translation']} [{claim['citation_id']}]" for claim in generated["claims"]) + "\n" + disclaimer
            runtime["semantic_validation"] = "English exact extraction; Russian numeric/negation guards. Semantic relevance and faithful translation are not automatically proven."
            response["answer_method"] = "generated"
            return finish("answered", "supported_conditional_general_information")
        except GenerationError as error:
            runtime["last_error"] = error.as_dict()
            return finish("service_error", error.code)
        except (ValueError, OSError, KeyError, TypeError) as error:
            runtime["last_error"] = {"code": type(error).__name__}
            return finish("service_error", "pipeline_validation_error")


@lru_cache(maxsize=1)
def _process_gemini_quota(policy):
    return GeminiQuota(policy)


@lru_cache(maxsize=1)
def _create_default_service(settings: ProviderSettings | None = None) -> RAGService:
    """One shared E5 encoder per process; callers can instead inject their existing one."""
    from rag.embeddings import E5Encoder
    from rag.index import LocalIndex
    from rag.retrieval import Retriever

    settings = settings or read_settings()
    def open_index():
        if settings.corpus_profile == "cloud":
            from rag.index import extend_cloud_index
            return extend_cloud_index(LocalIndex(profile="cloud"))
        return LocalIndex()

    if settings.provider == "deterministic":
        return RAGService(Retriever(open_index(), encoder_factory=E5Encoder), None, None,
                          config=dict(CONFIG, provider="deterministic", model_id=None))

    if settings.provider == "gemini":
        from rag.gemini import GeminiClient, GeminiConfig, GeminiTokenCounter
        config = dict(CONFIG, provider="gemini", model_id=settings.model_id,
                      context_tokens=16384, output_tokens=1024, prompt_margin_tokens=256,
                      timeout_seconds=float(settings.timeout_seconds), max_question_chars=settings.max_question_chars,
                      version="phase12.6d-gemini-v1")
        config.pop("tokenizer_revision", None)
        config.pop("base_url", None)
        client = GeminiClient(GeminiConfig(model_id=settings.model_id, timeout_seconds=settings.timeout_seconds),
                              api_key=settings.api_key, quota=_process_gemini_quota(settings.quota), defer_sdk=True)
        try:
            return RAGService(Retriever(open_index(), encoder_factory=E5Encoder), client,
                              GeminiTokenCounter(client), config=config)
        except Exception:
            client.close()
            raise

    from rag.context_budget import QwenTokenCounter
    client = LMStudioClient(LMStudioConfig(model_id=CONFIG["model_id"]))
    # Native state check is read-only; no load/download or runtime changes here.
    import httpx
    native_url = str(httpx.URL(client.config.base_url).copy_with(path="/api/v1/models"))
    state = client._request("GET", native_url)
    instances = [instance for model in state.get("models", []) for instance in model.get("loaded_instances", [])
                 if instance["id"] == CONFIG["model_id"]]
    if len(instances) != 1 or instances[0]["config"].get("context_length") != 2048 or instances[0]["config"].get("parallel") != 1:
        client.close()
        raise LMStudioError("model_unavailable", "The approved single loaded model/context must be available")
    try:
        index = open_index()
        counter = QwenTokenCounter()
        return RAGService(Retriever(index, encoder_factory=E5Encoder), client, counter)
    except (ValueError, OSError, KeyError, TypeError):
        client.close()
        raise


def get_default_service(settings: ProviderSettings | None = None) -> RAGService:
    # lru_cache alone can execute a concurrent first call twice; make initialization single-flight.
    with SERVICE_INIT_LOCK:
        return _create_default_service() if settings is None else _create_default_service(settings)


def infer(request: RAGRequest, *, service: RAGService | None = None, as_of: date | None = None) -> dict:
    """Public API with cheap preflight and structured startup errors, no hidden retries."""
    start = time.perf_counter()
    status, reason, missing = preflight(request)
    if status is None:
        try:
            engine = service if service is not None else get_default_service()
            result = engine.answer(request, as_of=as_of)
            result["runtime"]["api_total_seconds"] = time.perf_counter() - start
            return result
        except (GenerationError, ValueError, OSError, KeyError, TypeError) as error:
            status = "service_error"
            reason = error.code if isinstance(error, GenerationError) else "initialization_failed"
            missing = []
    ru = request.language == "ru"
    texts = {
        "clarification_required": ("Уточните данные путешественника или вопрос.", "Please clarify the traveler information or question."),
        "unsupported_profile": ("Этот профиль не покрыт проверенным корпусом.", "This profile is outside the verified corpus scope."),
        "insufficient_evidence": ("Недостаточно применимых проверенных сведений для ответа.", "There is insufficient applicable verified evidence to answer."),
        "service_error": ("Сервис справки недоступен или не готов.", "The guidance service is unavailable or not ready.")}
    return {"status": status, "reason": reason,
            "answer": guidance_error_text(reason, request.language, texts[status][0 if ru else 1]), "citations": [],
            "supporting_evidence": [], "missing_information": missing, "applicable_limitations": [],
            **guidance_fields(request),
            # No evidence was used; do not read the academic corpus on a cloud failure.
            "corpus_version": service.corpus_version if isinstance(service, RAGService) else hashlib.sha256(b"{}").hexdigest(),
            "runtime": {"attempts": 0, "api_total_seconds": time.perf_counter() - start,
                        "as_of": str(as_of or date.today()), "model_id": CONFIG["model_id"]}}
