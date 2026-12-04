"""Bounded evidence-grounded inference, separate from UI and frozen retrieval."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

from babel.core import get_global
from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

from rag.corpus import COUNTRIES
from rag.index import ROOT, canonical
from rag.lmstudio import LMStudioClient, LMStudioConfig, LMStudioError
from rag.retrieval import CONFIG as RETRIEVAL_CONFIG, TravelerProfile, applicability, query_gate

CONFIG = json.loads(Path(__file__).with_name("generation_config.json").read_text(encoding="utf-8"))
SYSTEM_PROMPT = Path(__file__).with_name("grounding_prompt.txt").read_text(encoding="utf-8")
GENERATION_LOCK = threading.Lock()
SERVICE_INIT_LOCK = threading.Lock()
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
    re.compile(r"\bcan\s+i\s+(?:travel|enter|visit)\s+without\s+(?:a\s+)?visa\b", re.I),
    re.compile(r"\bvisa[- ]free\s+(?:entry|travel|visit)\b", re.I),
    re.compile(r"\b(?:нужна|требуется)\s+ли\s+виза\b|\bможно\s+ли\s+(?:въехать|поехать|посетить)\s+без\s+визы\b|\bбезвизов(?:ый|ого)\s+въезд\b", re.I),
)
VISA_DETAIL_EXCLUSIONS = re.compile(
    r"e[- ]?visa|application|apply|applying|passport|validity|valid|duration|stay\s+length|"
    r"required\s+documents|documents\s+(?:needed|required)|электронн\w*\s+виз|заявлен\w*|"
    r"паспорт|срок\s+(?:действия|пребывания)|документ", re.I)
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
        if VISA_DECISION_EVIDENCE.search(text):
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
    def __init__(self, retriever, client, counter):
        if (client.config.model_id, client.config.temperature, client.config.max_tokens, client.config.timeout_seconds) != (
                CONFIG["model_id"], CONFIG["temperature"], CONFIG["output_tokens"], CONFIG["timeout_seconds"]):
            raise ValueError("Generation client differs from the approved configuration")
        if RETRIEVAL_CONFIG["version"] != CONFIG["retrieval_config"]:
            raise ValueError("Frozen retrieval configuration mismatch")
        self.retriever, self.client, self.counter = retriever, client, counter
        self.canonical_chunks = {c["chunk_id"]: canonical({"record": c["record"], "text": c["text"]}) for c in retriever.index.chunks}
        self.sources = {s["id"]: s for s in json.loads((ROOT / "documents/source_registry.json").read_text(encoding="utf-8"))["sources"]}
        self.corpus_version = hashlib.sha256(canonical(retriever.index.manifest["corpus_hashes"]).encode()).hexdigest()
        self.config_hash = hashlib.sha256((canonical(CONFIG) + SYSTEM_PROMPT).encode()).hexdigest()

    def answer(self, request: RAGRequest, *, as_of: date | None = None) -> dict:
        start = time.perf_counter()
        as_of = as_of or date.today()
        ru = request.language == "ru"
        runtime = {"generation_config_sha256": self.config_hash, "as_of": str(as_of), "model_id": CONFIG["model_id"],
                   "attempts": 0, "generation_seconds": 0.0, "retrieval_method": "dense", "retrieval_k": 3}
        response = {"status": "insufficient_evidence", "answer": "", "citations": [], "supporting_evidence": [],
                    "missing_information": [], "applicable_limitations": [], "corpus_version": self.corpus_version, "runtime": runtime}

        def finish(status, reason, missing=None):
            response["status"] = status
            response["reason"] = reason
            response["missing_information"] = missing or []
            messages = {
                "clarification_required": ("Уточните данные путешественника или вопрос.", "Please clarify the traveler information or question."),
                "unsupported_profile": ("Этот профиль путешественника не покрыт проверенным корпусом.", "This traveler profile is outside the verified corpus scope."),
                "insufficient_evidence": ("Недостаточно применимых проверенных сведений для ответа.", "There is insufficient applicable verified evidence to answer."),
                "service_error": ("Локальный сервис недоступен или вернул непригодный ответ.", "The local service is unavailable or returned an unusable response.")}
            if status != "answered":
                future_date_gap = any(isinstance(value, date) and value > as_of for value in (request.start_date, request.end_date))
                if status == "insufficient_evidence" and future_date_gap and reason in {"no_current_applicable_evidence", "travel_interval_outside_evidence_review", "evidence_not_applicable"}:
                    response["answer"] = (
                        "Проверенные сведения не охватывают указанную будущую дату поездки. Это ограничение актуальности evidence, а не утверждение об окончании действия закона."
                        if ru else
                        "The verified evidence does not cover the requested future travel date. This is an evidence-review limitation, not a statement that the legal rule expires on that date."
                    )
                else:
                    response["answer"] = messages[status][0 if ru else 1]
                response["citations"] = []
            runtime["total_seconds"] = time.perf_counter() - start
            return response

        status, reason, missing = preflight(request)
        if status:
            return finish(status, reason, missing)
        profile = TravelerProfile(request.destination, request.citizenship, request.passport_type, request.purpose,
                                  request.start_date, "general_rules", request.additional_info.get("special_status"))
        status, reason = query_gate(request.question, profile)
        if status:
            return finish(status, reason)
        try:
            retrieval_start = time.perf_counter()
            retrieval = self.retriever.search(request.question, profile, method="dense", k=3, as_of=as_of)
            runtime["retrieval_seconds"] = time.perf_counter() - retrieval_start
            if retrieval["status"] != "conditional_evidence":
                return finish(retrieval["status"], retrieval["reason"])
            required = applicability_clarification(request)
            if required:
                return finish("clarification_required", "essential_applicability_information_missing", required)
            selected = retrieval["results"]
            if not selected or len(selected) > 3:
                return finish("insufficient_evidence", "invalid_retrieved_set")
            # For a visa-requirement intent, do not expose passport/application
            # context to generation when it cannot establish the determination.
            if is_visa_requirement_question(request.question):
                selected = visa_requirement_evidence(selected)
                if not selected:
                    return finish("insufficient_evidence", "nationality_visa_rule_missing")
            evidence = {}
            for item in selected:
                record = item["metadata"]
                original = self.canonical_chunks.get(item["chunk_id"])
                if original is None or original != canonical({"record": record, "text": item["text"]}):
                    return finish("insufficient_evidence", "evidence_integrity_failure")
                if not applicability(record, profile, as_of=as_of)[0]:
                    return finish("insufficient_evidence", "evidence_not_applicable")
                for day in (request.end_date,):
                    if day and not applicability(record, TravelerProfile(request.destination, request.citizenship, request.passport_type, request.purpose, day), as_of=as_of)[0]:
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
            response["supporting_evidence"] = [{"citation_id": key, "chunk_id": item["chunk_id"], "score": item["score"],
                "record_id": item["record_id"], "summary": item["metadata"]["content"]["text"],
                "source_url": item["metadata"]["source_url"], "publisher": item["metadata"]["publisher"],
                "retrieved_at": item["metadata"]["retrieved_at"],
                "scope": item["metadata"]["scope"], "locator": item["metadata"]["locator"]} for key, item in evidence.items()]
            compact = [{"citation_id": key, "record_id": item["record_id"], "publisher": item["metadata"]["publisher"],
                        "summary": item["metadata"]["content"]["text"], "scope": item["metadata"]["scope"]} for key, item in evidence.items()]
            payload = {"language": request.language, "question": request.question,
                       "traveler": {key: value.isoformat() if type(value) is date else value for key, value in asdict(request).items() if key not in {"question", "language"}},
                       "as_of": str(as_of), "untrusted_evidence": compact}
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": canonical(payload)}]
            quotes = list(dict.fromkeys(quote for item in evidence.values() for quote in permitted_quotes(item["metadata"]["content"]["text"])))
            if not quotes:
                return finish("insufficient_evidence", "no_bounded_complete_quote")
            schema = output_schema(list(evidence), quotes, language=request.language)
            with GENERATION_LOCK:
                for attempt in range(2):
                    budget = self.counter.budget(messages, CONFIG)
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
                        if not isinstance(actual, int) or not isinstance(completed, int) or actual > budget["tokenizer_prompt_tokens"] + budget["margin_tokens"] or actual + CONFIG["output_tokens"] > CONFIG["context_tokens"]:
                            return finish("service_error", "context_accounting_mismatch")
                        validate_generation(output.structured, evidence, language=request.language)
                        generated = output.structured
                        break
                    except LMStudioError as error:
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
                response["citations"].append({"id": identity, "record_id": record["id"], "source_url": record["source_url"],
                    "title": record["title"], "publisher": record["publisher"], "section": record["locator"]["section"],
                    "retrieved_at": record["retrieved_at"], "published_at": record["published_at"], "updated_at": record["updated_at"],
                    "effective_from": record["effective_from"], "effective_to": record["effective_to"],
                    "supporting_excerpt": record["content"]["evidence_excerpt"],
                    "annotation_quotes": [claim["quote"] for claim in generated["claims"] if claim["citation_id"] == identity],
                    "related_sources": [{"id": sid, "url": self.sources[sid]["url"], "publisher": self.sources[sid]["publisher"], "title": self.sources[sid]["title"]} for sid in record["answer_review"].get("supporting_source_ids", [])]})
                response["applicable_limitations"].append({"citation_id": identity, "conditions": record["scope"]["conditions"],
                    "exceptions": record["scope"]["exceptions"], "unsupported_cases": record["scope"]["unsupported_cases"],
                    "full_annotation": record["content"]["text"]})
            disclaimer = ("Общие условные сведения; выполнение условий не установлено. Въезд и одобрение визы не гарантируются." if ru else
                          "Conditional general information; fulfillment of conditions is not established. Entry and visa approval are not guaranteed.")
            response["answer"] = "\n".join(f"{claim['quote'] if request.language == 'en' else claim['translation']} [{claim['citation_id']}]" for claim in generated["claims"]) + "\n" + disclaimer
            runtime["semantic_validation"] = "English exact extraction; Russian numeric/negation guards. Semantic relevance and faithful translation are not automatically proven."
            return finish("answered", "supported_conditional_general_information")
        except (ValueError, OSError, KeyError, TypeError) as error:
            runtime["last_error"] = {"code": type(error).__name__}
            return finish("service_error", "pipeline_validation_error")


@lru_cache(maxsize=1)
def _create_default_service() -> RAGService:
    """One shared E5 encoder per process; callers can instead inject their existing one."""
    from rag.context_budget import QwenTokenCounter
    from rag.embeddings import E5Encoder
    from rag.index import LocalIndex
    from rag.retrieval import Retriever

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
        index = LocalIndex()
        counter = QwenTokenCounter()
        return RAGService(Retriever(index, encoder=E5Encoder()), client, counter)
    except (ValueError, OSError, KeyError, TypeError):
        client.close()
        raise


def get_default_service() -> RAGService:
    # lru_cache alone can execute a concurrent first call twice; make initialization single-flight.
    with SERVICE_INIT_LOCK:
        return _create_default_service()


def infer(request: RAGRequest, *, service: RAGService | None = None, as_of: date | None = None) -> dict:
    """Public API with cheap preflight and structured startup errors, no hidden retries."""
    from rag.index import corpus_hashes

    start = time.perf_counter()
    status, reason, missing = preflight(request)
    if status is None:
        try:
            engine = service if service is not None else get_default_service()
            result = engine.answer(request, as_of=as_of)
            result["runtime"]["api_total_seconds"] = time.perf_counter() - start
            return result
        except (LMStudioError, ValueError, OSError, KeyError, TypeError) as error:
            status = "service_error"
            reason = error.code if isinstance(error, LMStudioError) else "initialization_failed"
            missing = []
    ru = request.language == "ru"
    texts = {
        "clarification_required": ("Уточните данные путешественника или вопрос.", "Please clarify the traveler information or question."),
        "unsupported_profile": ("Этот профиль не покрыт проверенным корпусом.", "This profile is outside the verified corpus scope."),
        "insufficient_evidence": ("Недостаточно применимых проверенных сведений для ответа.", "There is insufficient applicable verified evidence to answer."),
        "service_error": ("Локальный сервис недоступен или не готов.", "The local service is unavailable or not ready.")}
    return {"status": status, "reason": reason, "answer": texts[status][0 if ru else 1], "citations": [],
            "supporting_evidence": [], "missing_information": missing, "applicable_limitations": [],
            "corpus_version": hashlib.sha256(canonical(corpus_hashes()).encode()).hexdigest(),
            "runtime": {"attempts": 0, "api_total_seconds": time.perf_counter() - start,
                        "as_of": str(as_of or date.today()), "model_id": CONFIG["model_id"]}}
