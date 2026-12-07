"""Offline full-release smoke and Linux process high-water RSS measurement."""
import argparse
from datetime import date
import json
import os
from statistics import median
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

from deploy.provision import ROOT, artifact_manifest, verify_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-rehearsal", action="store_true",
                        help="Run the same checks on Windows without claiming Linux timing or RSS.")
    args = parser.parse_args()
    linux = sys.platform == "linux"
    if not linux and not (sys.platform == "win32" and args.windows_rehearsal):
        parser.error("Native Linux required unless explicitly rehearsing on Windows.")

    started = perf_counter()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GEMINI_API_KEY="",
                      RAG_PROVIDER="gemini", RAG_CORPUS_PROFILE="cloud")
    verify_files(ROOT, artifact_manifest())
    verified = perf_counter()

    from bs4 import BeautifulSoup
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import torch
    import xgboost

    import app
    from rag.gemini import GeminiClient

    if linux and (torch.version.cuda is not None or xgboost.build_info()["USE_CUDA"]):
        raise RuntimeError("Validation requires the production CPU wheels.")

    config = {"PORTFOLIO_ENABLED": True, "PORTFOLIO_ENABLE_SENTIMENT": True}
    fields = {
        "country": "France", "destination": "FRA", "citizenship": "KGZ", "question": "Is a visa required?",
        "arrival_date": "2027-07-15", "hotel": "City Hotel", "meal": "BB", "lead_time": "30",
        "stays_in_weekend_nights": "0", "stays_in_week_nights": "1", "adults": "2", "children": "0", "babies": "0",
    }
    # Fix the regression's legal reference date to the frozen evidence review.
    infer = app.grounded.infer
    transport = Mock(side_effect=AssertionError("Real Gemini transport is forbidden in this check."))
    with (
        patch.object(st, "secrets", SimpleNamespace(to_dict=lambda: config)),
        patch.object(GeminiClient, "_call", transport),
        patch.object(app.grounded, "infer", side_effect=lambda request, **kwargs:
                     infer(request, as_of=date(2026, 12, 6), **kwargs)),
    ):
        startup = AppTest.from_file(ROOT / "deploy/streamlit_app.py").run(timeout=120)
        assert not startup.exception and not startup.error and not startup.info
        assert len(BeautifulSoup(app.read_markup(), "html.parser").select('[role="tab"]')) == 4
        ready = perf_counter()

        price = app.price_result(fields)
        price_done = perf_counter()
        assert price.get("adjusted_adr", 0) > 0
        reviews = ["The room was spotless and the staff were friendly and helpful. An excellent hotel."] * 10
        review_fields = {"reviews": reviews}
        sentiment = app.review_batch_result(review_fields)
        sentiment_done = perf_counter()
        assert sentiment["total"] == 10 and sentiment["accepted"] > 0
        travel_fields = {**fields, "language": "ru", "question": "Нужна ли виза?", "start_date": "2030-06-15"}
        travel = app.rag_result(travel_fields)
        travel_done = perf_counter()
        assert travel["visa_outcome"] == "visa_required" and travel["guidance_mode"] == "last_known"
        assert travel["temporal_warning"] and travel["citations"]
        combined = app.combined_result(fields)
        assert combined["price"].get("adjusted_adr", 0) > 0 and combined["rag"]["visa_outcome"] == "visa_required"
        local = app.combined_result({**fields, "destination": "TUR",
                                     "question": "What is the passport validity requirement?"})
        assert local["price"].get("adjusted_adr", 0) > 0
        assert local["rag"]["answer_method"] == "deterministic"
        blocked = app.combined_result({**fields, "destination": "TUR",
                                       "question": "What departure tax applies?"})
        assert blocked["price"].get("adjusted_adr", 0) > 0
        assert blocked["rag"]["status"] == "insufficient_evidence"
        cold_checks_done = perf_counter()

        warm_latency = {}
        for name, handler, payload, expected in (
            ("price", app.price_result, fields, price),
            ("sentiment", app.review_batch_result, review_fields, sentiment),
            ("travel", app.rag_result, travel_fields, travel),
            ("combined", app.combined_result, fields, combined),
        ):
            samples = []
            for _ in range(3):
                warm_start = perf_counter()
                actual = handler(payload)
                samples.append(round((perf_counter() - warm_start) * 1000, 2))
                # Runtime fields vary; retain the substantive outcome checks.
                if name in {"price", "sentiment"}:
                    assert actual == expected
                else:
                    actual_rag = actual if name == "travel" else actual["rag"]
                    expected_rag = expected if name == "travel" else expected["rag"]
                    for key in ("status", "visa_outcome", "guidance_mode", "citations"):
                        assert actual_rag[key] == expected_rag[key]
                    if name == "combined":
                        assert actual["price"] == expected["price"]
            warm_latency[name] = {"samples": samples, "median": median(samples)}
        transport.assert_not_called()
        finished = perf_counter()

    # Synthetic SDK response exercises the adapter without approving any evidence.
    from google.genai import types
    from rag.grounded import output_schema

    fixture = {"status": "insufficient_evidence", "reason_code": "insufficient_evidence",
               "claims": [], "missing_information": []}
    sdk = Mock()
    client = GeminiClient(sdk_client=sdk)
    sdk.models.generate_content.return_value = types.GenerateContentResponse(
        candidates=[{"content": {"role": "model", "parts": [{"text": json.dumps(fixture)}]},
                     "finish_reason": "STOP"}],
        usage_metadata={"prompt_token_count": 30, "candidates_token_count": 12, "total_token_count": 42},
        model_version=client.config.model_id,
    )
    with patch.object(GeminiClient, "_models", return_value=sdk.models):
        mocked = client.chat(
            [{"role": "system", "content": "Synthetic fixture only."},
             {"role": "user", "content": "Is the evidence sufficient?"}],
            schema=output_schema(["Cfixture"], ["Synthetic citation."], language="en"),
        )
    assert mocked.structured == fixture
    sdk.models.generate_content.assert_called_once()
    assert sdk.models.generate_content.call_args.kwargs["config"]["tools"] == []

    metrics = {
        "platform": sys.platform,
        "verify_installed_artifacts_seconds": round(verified - started, 3),
        "cold_entrypoint_seconds": round(ready - started, 3),
        "first_price_seconds": round(price_done - ready, 3),
        "first_sentiment_seconds": round(sentiment_done - price_done, 3),
        "first_travel_seconds": round(travel_done - sentiment_done, 3),
        "cold_four_workflow_validation_seconds": round(cold_checks_done - started, 3),
        "warm_handler_ms": warm_latency,
        "total_validation_seconds": round(finished - started, 3),
    }
    if linux:
        import resource

        metrics["peak_process_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
