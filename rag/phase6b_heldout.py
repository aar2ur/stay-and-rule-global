"""Single frozen held-out reliability evaluation; never opens the original final set."""
from __future__ import annotations

import json
import statistics
import time
from datetime import date
from pathlib import Path

import rag.grounded as grounded
from rag.context_budget import QwenTokenCounter
from rag.embeddings import E5Encoder
from rag.grounded import RAGRequest, RAGService, infer
from rag.index import LocalIndex
from rag.lmstudio import LMStudioClient, LMStudioConfig
from rag.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 12, 2)
grounded.CONFIG = json.loads((ROOT / "rag/generation_config_phase6b.json").read_text(encoding="utf-8"))


def run(output: Path = ROOT / "reports/rag_phase6b_heldout.json") -> None:
    questions = [json.loads(line) for line in (ROOT / "documents/evaluation/heldout_phase6b.jsonl").read_text(encoding="utf-8").splitlines() if line]
    refs = {row["id"]: row for row in (json.loads(line) for line in (ROOT / "documents/evaluation/heldout_phase6b_references.jsonl").read_text(encoding="utf-8").splitlines() if line)}
    encoder = E5Encoder()
    service_retriever = Retriever(LocalIndex(), encoder=encoder)
    counter = QwenTokenCounter()
    rows = []
    started = time.perf_counter()
    with LMStudioClient(LMStudioConfig(model_id=grounded.CONFIG["model_id"], temperature=grounded.CONFIG["temperature"], max_tokens=grounded.CONFIG["output_tokens"], timeout_seconds=grounded.CONFIG["timeout_seconds"])) as client:
        service = RAGService(service_retriever, client, counter)
        for q in questions:
            req = RAGRequest(q["destination_country"], q["citizenship"], q["question"], q["passport_type"], q["purpose"], q["language"], date.fromisoformat(q["trip_date"]) if q.get("trip_date") else None)
            actual = infer(req, service=service, as_of=AS_OF)
            expected = refs[q["id"]]["expected_status"]
            rows.append({"id": q["id"], "expected_status": expected, "actual_status": actual["status"], "reason": actual.get("reason"), "evidence_ids": [c["id"] for c in actual["citations"]], "status_match": actual["status"] == expected, "answer": actual["answer"], "result": actual})
    report = {"phase": "6B", "version": grounded.CONFIG["version"], "heldout_questions": len(rows), "final_evaluation_used": False, "frozen_before_run": True,
              "total_seconds": time.perf_counter() - started, "median_api_seconds": statistics.median(r["result"]["runtime"].get("api_total_seconds", 0.0) for r in rows),
              "exact_status_matches": sum(r["status_match"] for r in rows), "rows": rows,
              "limitations": ["This is a held-out reliability check, not a replacement for the original frozen Phase 6 evaluation.", "Semantic claim review remains manual."]}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(output), "questions": len(rows), "exact_status_matches": report["exact_status_matches"], "median_api_seconds": report["median_api_seconds"]}, ensure_ascii=False))


if __name__ == "__main__":
    run()
