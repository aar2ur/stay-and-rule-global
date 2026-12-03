"""One-shot frozen Phase 6 evaluation; opens the final set only for evaluation."""
from __future__ import annotations

import csv
import json
import statistics
import time
from datetime import date
from pathlib import Path

from rag.grounded import RAGRequest, RAGService, infer
from rag.index import ROOT, LocalIndex
from rag.context_budget import QwenTokenCounter
from rag.embeddings import E5Encoder
from rag.lmstudio import LMStudioClient, LMStudioConfig
from rag.grounded import CONFIG
from rag.retrieval import Retriever, TravelerProfile, applicability

AS_OF = date(2026, 12, 2)


def profile(q: dict) -> TravelerProfile:
    return TravelerProfile(q["destination_country"], q["citizenship"], q["passport_type"], q["purpose"],
                           date.fromisoformat(q["trip_date"]) if q.get("trip_date") else None)


def expected_status(ref: dict) -> str:
    if ref["status"] == "answerable" and ref["claim_type"] == "regulatory":
        return "answered"
    if ref["status"] == "clarification_required":
        return "clarification_required"
    return "insufficient_evidence"


def run(output: Path = ROOT / "reports/rag_phase6_final_evaluation.json") -> None:
    questions = [json.loads(line) for line in (ROOT / "documents/evaluation/final.jsonl").read_text(encoding="utf-8").splitlines() if line]
    references = {json.loads(line)["id"]: json.loads(line) for line in (ROOT / "documents/evaluation/final_references.jsonl").read_text(encoding="utf-8").splitlines() if line}
    encoder = E5Encoder()
    retriever = Retriever(LocalIndex(), encoder=encoder)
    counter = QwenTokenCounter()
    rows: list[dict] = []
    retrieval: dict = {}
    for method in ("tfidf", "dense"):
        recalls = {1: [], 3: [], 5: []}
        mrr: list[float] = []
        violations = 0
        method_rows = []
        for q in questions:
            ref = references[q["id"]]
            result = retriever.search(q["question"], profile(q), method=method, k=5, as_of=AS_OF)
            retrieved = [item["record_id"] for item in result["results"]]
            gold = {e["record_id"] for e in ref["evidence"] if e.get("record_id")}
            eligible = ref["status"] == "answerable" and ref["claim_type"] == "regulatory"
            if eligible:
                record_map = {chunk["record_id"]: chunk["record"] for chunk in retriever.index.chunks}
                applicable_gold = {record for record in gold if record in record_map and applicability(record_map[record], profile(q), as_of=AS_OF)[0]}
                if applicable_gold:
                    for k in recalls:
                        recalls[k].append(len(applicable_gold & set(retrieved[:k])) / len(applicable_gold))
                    ranks = [i for i, record in enumerate(retrieved, 1) if record in applicable_gold]
                    mrr.append(1 / min(ranks) if ranks else 0.0)
            violations += sum(not applicability(item["metadata"], profile(q), as_of=AS_OF)[0] for item in result["results"])
            method_rows.append({"id": q["id"], "ranking_eligible": eligible, "gold_record_ids": sorted(gold),
                                "retrieved": [{"record_id": item["record_id"], "score": item["score"], "source_url": item["metadata"]["source_url"]} for item in result["results"]]})
        retrieval[method] = {"recall_at_k": {str(k): statistics.mean(v) if v else None for k, v in recalls.items()},
                             "mrr_at_5": statistics.mean(mrr) if mrr else None, "ranking_denominator": len(mrr),
                             "metadata_filter_violations": violations, "rows": method_rows}
    with LMStudioClient(LMStudioConfig(model_id=CONFIG["model_id"], temperature=CONFIG["temperature"],
                                       max_tokens=CONFIG["output_tokens"], timeout_seconds=CONFIG["timeout_seconds"])) as client:
        service = RAGService(retriever, client, counter)
        generation_rows = []
        start = time.perf_counter()
        for q in questions:
            ref = references[q["id"]]
            request = RAGRequest(q["destination_country"], q["citizenship"], q["question"], q["passport_type"], q["purpose"], q["language"])
            actual = infer(request, service=service, as_of=AS_OF)
            expected = expected_status(ref)
            citation_ids = [c["id"] for c in actual["citations"]]
            valid = all(citation_ids) and len(citation_ids) == len(set(citation_ids))
            status_match = actual["status"] == expected
            generation_rows.append({"id": q["id"], "question": q["question"], "expected_status": expected,
                                    "reference_status": ref["status"], "claim_type": ref["claim_type"],
                                    "actual_status": actual["status"], "reason": actual.get("reason"),
                                    "evidence_ids": citation_ids, "citation_valid": valid,
                                    "automated_status_match": status_match, "semantic_review": "pending_manual_review",
                                    "answer": actual["answer"], "result": actual})
        total = time.perf_counter() - start
    report = {"phase": 6, "as_of": str(AS_OF), "final_evaluation_used": True,
              "configuration_frozen": True, "generation_requests": len(generation_rows),
              "generation_total_seconds": total, "generation_median_seconds": statistics.median(r["result"]["runtime"].get("api_total_seconds", 0.0) for r in generation_rows),
              "retrieval": retrieval, "rows": generation_rows,
              "limitations": ["Automated status/citation checks do not establish semantic legal correctness.",
                              "Documentary references are reported separately and are not promoted to regulatory answers.",
                              "Manual claim-level review is required before reporting semantic answer accuracy."]}
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (ROOT / "reports/rag_phase6_final_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "expected_status", "actual_status", "reason", "evidence_ids", "citation_valid", "automated_status_match", "semantic_review"])
        writer.writeheader()
        for row in generation_rows:
            writer.writerow({key: row[key] if key != "evidence_ids" else ";".join(row[key]) for key in writer.fieldnames})
    print(json.dumps({"report": str(output), "questions": len(questions), "retrieval": {m: {k: v for k, v in values.items() if k != "rows"} for m, values in retrieval.items()},
                      "automated_status_matches": sum(row["automated_status_match"] for row in generation_rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run()
