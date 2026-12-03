"""Development-only retrieval experiment. This module never opens final questions."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import psutil

from rag.corpus import ROOT, read_jsonl
from rag.embeddings import DEFAULT_MODEL, E5Encoder
from rag.index import DEFAULT_INDEX, LocalIndex, build_index, dependency_versions, digest
from rag.retrieval import Retriever, TravelerProfile, applicability

AS_OF = date(2026, 12, 2)
REPORT = ROOT / "reports/rag_phase3_development.json"


def profile_for(question):
    return TravelerProfile(question["destination_country"], question["citizenship"],
                           question["passport_type"], question["purpose"],
                           date.fromisoformat(question["trip_date"]) if question["trip_date"] else None)


def cold_worker(method, index_path=DEFAULT_INDEX):
    start = time.perf_counter()
    encoder = E5Encoder() if method == "dense" else None
    retriever = Retriever(LocalIndex(index_path), encoder=encoder)
    question = read_jsonl(ROOT / "documents/evaluation/development.jsonl")[0]
    result = retriever.search(question["question"], profile_for(question), method=method, as_of=AS_OF)
    print(json.dumps({"initialization_and_first_query_seconds": time.perf_counter() - start,
                      "rss_bytes": psutil.Process().memory_info().rss, "status": result["status"]}))


def run(index_path=DEFAULT_INDEX):
    process = psutil.Process()
    start_rss = process.memory_info().rss
    peaks = [start_rss]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.02):
            peaks.append(process.memory_info().rss)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    start = time.perf_counter()
    encoder = E5Encoder()
    load_seconds = time.perf_counter() - start
    probe = ["Правила туристической поездки", "Passport conditions for tourists"]
    start = time.perf_counter()
    first = encoder.encode(probe, kind="query")
    probe_seconds = time.perf_counter() - start
    second = encoder.encode(probe, kind="query")
    difference = float(np.max(np.abs(first - second)))
    if not np.allclose(first, second, atol=1e-6, rtol=1e-5):
        raise ValueError("CPU embedding determinism check failed")
    start = time.perf_counter()
    built_now = not (index_path / "manifest.json").exists()
    if built_now:
        build_index(index_path, encoder, as_of=AS_OF)
    build_seconds = time.perf_counter() - start
    index = LocalIndex(index_path)
    retriever = Retriever(index, encoder=encoder)
    questions = read_jsonl(ROOT / "documents/evaluation/development.jsonl")
    references = {r["id"]: r for r in read_jsonl(ROOT / "documents/evaluation/development_references.jsonl")}
    results = {}
    for method in ("tfidf", "dense"):
        rows, recalls, reciprocal_ranks, times, violations = [], {1: [], 3: [], 5: []}, [], [], 0
        for question in questions:
            profile = profile_for(question)
            samples = []
            for _ in range(3):
                start = time.perf_counter()
                result = retriever.search(question["question"], profile, method=method, k=5, as_of=AS_OF)
                samples.append(time.perf_counter() - start)
            times.extend(samples)
            reference = references[question["id"]]
            # Only applicable answer-eligible normative labels belong in the ranking denominator.
            gold = {e["record_id"] for e in reference["evidence"] if e["record_id"]}
            normative = reference["status"] == "answerable" and reference["claim_type"] == "regulatory"
            retrieved = [r["record_id"] for r in result["results"]]
            if normative:
                record_map = {c["record_id"]: c["record"] for c in index.chunks}
                if not gold or any(r not in record_map or not applicability(record_map[r], profile, as_of=AS_OF)[0] for r in gold):
                    raise ValueError("Development ranking label is not applicable to the experiment")
                for k in recalls:
                    recalls[k].append(len(gold & set(retrieved[:k])) / len(gold))
                ranks = [i for i, record in enumerate(retrieved, 1) if record in gold]
                reciprocal_ranks.append(1 / min(ranks) if ranks else 0)
            for item in result["results"]:
                violations += not applicability(item["metadata"], profile, as_of=AS_OF)[0]
            rows.append({"id": question["id"], "language": question["language"], "reference_status": reference["status"],
                         "reference_claim_type": reference["claim_type"], "ranking_eligible": normative,
                         "gold_record_ids": sorted(gold), "status": result["status"], "reason": result["reason"],
                         "retrieved": [{"id": r["record_id"], "score": r["score"], "url": r["metadata"]["source_url"]} for r in result["results"]],
                         "warm_seconds_median": statistics.median(samples)})
        start = time.perf_counter()
        child = subprocess.run([sys.executable, "-X", "utf8", "-m", "rag.evaluate", "--cold-worker", method, "--index", str(index_path)],
                               cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
        cold_total = time.perf_counter() - start
        cold = json.loads(child.stdout)
        results[method] = {"ranking_denominator": len(reciprocal_ranks), "total_development_questions": len(questions),
                           "recall_at_k": {str(k): statistics.mean(values) for k, values in recalls.items()},
                           "mrr_at_5": statistics.mean(reciprocal_ranks), "metadata_filter_violations": violations,
                           "policy_scenarios": [r for r in rows if r["reference_status"] != "answerable"],
                           "unindexed_documentary_scenarios": [r["id"] for r in rows if r["reference_claim_type"] == "documentary"],
                           "warm_seconds_median_all_queries": statistics.median(times),
                           "warm_seconds_p95_all_queries": float(np.percentile(times, 95)),
                           "warm_seconds_median_ranked_queries": statistics.median([r["warm_seconds_median"] for r in rows if r["ranking_eligible"]]),
                           "cold_fresh_process_total_seconds": cold_total, "cold_worker": cold, "rows": rows}
    stop.set()
    thread.join()
    provenance = json.loads((DEFAULT_MODEL / "provenance.json").read_text(encoding="utf-8"))
    report = {"phase": 3, "as_of": str(AS_OF), "python": platform.python_version(), "platform": platform.platform(),
              "dependencies": dependency_versions(), "experiment": "development-only; conditional general rules, not personalized eligibility",
              "development_sha256": digest(ROOT / "documents/evaluation/development.jsonl"),
              "development_references_sha256": digest(ROOT / "documents/evaluation/development_references.jsonl"),
              "model": provenance, "encoder_load_seconds": load_seconds, "two_query_first_encode_seconds": probe_seconds,
              "index_build_or_existing_open_seconds": build_seconds, "embedding_max_absolute_repeat_difference": difference,
              "index_built_in_this_run": built_now,
              "rss_before_encoder_bytes": start_rss, "rss_sampled_peak_bytes": max(peaks),
              "rss_peak_increase_bytes": max(peaks) - start_rss, "memory_sample_interval_seconds": 0.02,
              "index_bytes": sum(p.stat().st_size for p in index_path.iterdir() if p.is_file()),
              "index_countries": dict(Counter(c["record"]["destination_country"] for c in index.chunks)),
              "tokens_range": [min(c["tokens"] for c in index.chunks), max(c["tokens"] for c in index.chunks)],
              "methods": results,
              "limitations": ["All ten development questions concern Kyrgyzstan; country coverage is not five-country ranking accuracy.",
                              "Four documentary oracles have no eligible indexed gold; reported separately, not treated as retrieval successes.",
                              "Russian normative ranking has no development labels; bilingual smoke tests are not evaluation metrics.",
                              "General-rule evidence retains unresolved conditions and exceptions. Personal advice requires clarification.",
                              "Process-cold latency includes startup and exit; OS filesystem cache is not cleared.",
                              "Warm samples include six policy/documentary gate paths; normative-only latency is also reported.",
                              "Memory is sampled process RSS, excluding separate cold-worker subprocesses."]}
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "methods": {key: {k: v for k, v in value.items() if k != "rows"} for key, value in results.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold-worker", choices=["tfidf", "dense"])
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()
    cold_worker(args.cold_worker, args.index) if args.cold_worker else run(args.index)
