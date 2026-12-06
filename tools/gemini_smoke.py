"""Opt-in Free Tier smoke: synthetic inputs, six API calls at most, no retries."""
import argparse
from copy import deepcopy
import json
import logging
from time import perf_counter

from rag.gemini import GeminiClient, GeminiConfig, GeminiTokenCounter
from rag.generation import GenerationError
from rag.grounded import InvalidGeneration, SYSTEM_PROMPT, output_schema, validate_generation
from rag.provider_config import read_settings

QUOTE = "The fictional museum opens at 9."
CITATION = "C00000001"
EVIDENCE = {CITATION: {"metadata": {"content": {"text": QUOTE}}}}
CASES = (
    ("en_grounded", "en", "When does the fictional museum open?", "answered"),
    ("ru_grounded", "ru", "Во сколько открывается вымышленный музей?", "answered"),
    ("en_abstention", "en", "What is the fictional museum's street address?", "insufficient_evidence"),
)


def check_negative_controls():
    valid = {"status": "answered", "reason_code": "supported", "missing_information": [],
             "claims": [{"citation_id": CITATION, "quote": QUOTE,
                         "translation": "Вымышленный музей открывается в 9 часов."}]}
    validate_generation(valid, EVIDENCE, language="ru")
    for field, value, code in (
        ("citation_id", "C99999999", "invalid_schema_or_citation"),
        ("translation", "Вымышленный музей открывается в 10 часов.", "translation_numbers_changed"),
    ):
        invalid = deepcopy(valid)
        invalid["claims"][0][field] = value
        try:
            validate_generation(invalid, EVIDENCE, language="ru")
        except InvalidGeneration as error:
            if error.code == code:
                continue
        raise RuntimeError("Negative control failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-free-tier", action="store_true",
                        help="Confirm the key belongs to an unbilled Free Tier project and the model is free.")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    attempts = 0
    client = None
    step = "preflight"
    started = perf_counter()
    try:
        check_negative_controls()
        print("Local citation and numeric negative controls passed.", flush=True)
        if not args.confirm_free_tier:
            raise GenerationError("free_tier_not_confirmed", "No API calls authorized")
        settings = read_settings()
        if settings.provider != "gemini":
            raise GenerationError("gemini_not_selected", "Set RAG_PROVIDER=gemini")
        client = GeminiClient(GeminiConfig(model_id=settings.model_id), api_key=settings.api_key)
        counter = GeminiTokenCounter(client)
        print(json.dumps({"model": settings.model_id}), flush=True)
        for label, language, question, expected in CASES:
            schema = output_schema([CITATION], [QUOTE], language=language)
            payload = {"language": language, "question": question,
                       "untrusted_evidence": [{"citation_id": CITATION, "summary": QUOTE}]}
            messages = [{"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
            step = label + ":count"
            started = perf_counter()
            attempts += 1
            budget = counter.budget_with_schema(messages, {
                "context_tokens": 16384, "prompt_margin_tokens": 256,
                "output_tokens": client.config.max_tokens}, schema)
            print(json.dumps({"step": step, "ms": round((perf_counter()-started)*1000),
                              "tokens": budget["tokenizer_prompt_tokens"], "fits": budget["fits"]}), flush=True)
            if not budget["fits"]:
                raise GenerationError("context_overflow", "Token budget exceeded")
            step = label + ":generate"
            started = perf_counter()
            attempts += 1
            result = client.chat(messages, schema=schema)
            print(json.dumps({"step": step, "ms": round(result.elapsed_seconds*1000),
                              "usage": result.usage}), flush=True)
            prompt = result.usage["prompt_tokens"]
            if (prompt > budget["tokenizer_prompt_tokens"] + budget["margin_tokens"]
                    or prompt + budget["reserved_output_tokens"] > budget["context_limit"]):
                raise GenerationError("context_accounting_mismatch", "Token budget exceeded")
            validate_generation(result.structured, EVIDENCE, language=language)
            if result.structured["status"] != expected:
                raise GenerationError("unexpected_answer_status", "Smoke expectation not met")
            print(json.dumps({"case": label, "status": expected, "validated": True}), flush=True)
        return 0
    except (GenerationError, InvalidGeneration) as error:
        info = {"step": step, "code": error.code, "http_status": getattr(error, "status_code", None)}
        if attempts:
            info["ms"] = round((perf_counter()-started)*1000)
        print(json.dumps(info), flush=True)
        return 1
    except Exception:
        print(json.dumps({"step": step, "code": "unexpected_smoke_error"}), flush=True)
        return 1
    finally:
        print(json.dumps({"api_attempts": attempts}), flush=True)
        if client is not None:
            try:
                client.close()
            except Exception:
                print('{"code": "client_close_failed"}', flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
