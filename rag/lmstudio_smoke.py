"""Real local transport/model probes, without corpus prompting or final questions."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path

import psutil

from rag.lmstudio import LMStudioClient, LMStudioConfig, LMStudioError

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/rag_phase4_runtime.json"
MODEL_KEY = "qwen3-4b-instruct-2507"
JSON_SCHEMA = {"type": "object", "properties": {"status": {"const": "ok"}, "language": {"const": "ru"},
               "count": {"type": "integer", "const": 2}}, "required": ["status", "language", "count"], "additionalProperties": False}


def run_command(arguments, timeout=60):
    result = subprocess.run(arguments, capture_output=True, text=True, encoding="utf-8", errors="replace",
                            timeout=timeout, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if result.returncode:
        raise RuntimeError(f"Local command failed: {arguments[0:2]}: {result.stderr[:300]}")
    return result.stdout


def gpu_snapshot():
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    try:
        text = run_command([executable, "--query-gpu=memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], timeout=3)
        used, free, utilization = [int(value.strip()) for value in text.strip().splitlines()[0].split(",")]
        return {"used_mib": used, "free_mib": free, "utilization_percent": utilization}
    except (ValueError, RuntimeError, subprocess.TimeoutExpired):
        return None


class ResourceSampler:
    """Global RAM/VRAM and observed process working sets; not exclusive attribution."""
    def __init__(self):
        self.samples = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        while not self.stop.is_set():
            lm_rss, observed = 0, []
            for process in psutil.process_iter(["pid", "name", "memory_info"]):
                try:
                    name = (process.info["name"] or "").lower()
                    if any(part in name for part in ("lm studio", "llm", "llama")):
                        lm_rss += process.info["memory_info"].rss
                        observed.append({"pid": process.pid, "name": process.info["name"]})
                except (psutil.Error, AttributeError):
                    continue
            self.samples.append({"time": time.perf_counter(), "available_ram_bytes": psutil.virtual_memory().available,
                                 "python_rss_bytes": psutil.Process().memory_info().rss,
                                 "lm_named_process_rss_sum_bytes": lm_rss, "lm_processes": observed, "gpu": gpu_snapshot()})
            self.stop.wait(0.25)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(timeout=5)

    def summary(self):
        samples = self.samples
        gpu = [s["gpu"] for s in samples if s["gpu"] is not None]
        intervals = [b["time"] - a["time"] for a, b in zip(samples, samples[1:])]
        return {"sample_count": len(samples), "post_poll_wait_seconds": 0.25,
                "observed_interval_seconds_median": statistics.median(intervals) if intervals else None,
                "min_available_ram_bytes": min((s["available_ram_bytes"] for s in samples), default=None),
                "peak_python_rss_bytes": max((s["python_rss_bytes"] for s in samples), default=None),
                "peak_lm_named_process_rss_sum_bytes": max((s["lm_named_process_rss_sum_bytes"] for s in samples), default=None),
                "peak_global_gpu_used_mib": max((s["used_mib"] for s in gpu), default=None),
                "min_global_gpu_free_mib": min((s["free_mib"] for s in gpu), default=None),
                "peak_global_gpu_utilization_percent": max((s["utilization_percent"] for s in gpu), default=None),
                "observed_processes": list({(p["pid"], p["name"]): p for s in samples for p in s["lm_processes"]}.values()),
                "limitations": "Polling also takes time beyond the 0.25s wait; observed intervals are measured. Samples may miss short peaks. Global VRAM includes other apps; summed working sets may double-count shared pages. Process names may omit backend children. This is not private committed RAM."}


def run(config: LMStudioConfig, *, reload_model=False, with_e5=False, output=OUTPUT):
    report = {"phase": 4, "execution": "real_local_llm_not_mocked", "base_url": config.base_url,
              "model_id": config.model_id, "settings": {"temperature": config.temperature, "max_tokens": config.max_tokens,
              "timeout_seconds": config.timeout_seconds}, "corpus_or_final_questions_sent": False,
              "cold_definition": "Explicit reload of already-downloaded GGUF then first completion; OS disk cache not cleared" if reload_model else "First completion in this script on an already available model; not a verified cold load",
              "probes": [], "passed": False}
    try:
        with ResourceSampler() as sampler, LMStudioClient(config) as client:
            if reload_model:
                if config.model_id != "stay-rule-qwen3-4b-q4km":
                    raise ValueError("Reload only the dedicated Phase 4 identifier; other loaded models are left alone")
                executable = shutil.which("lms")
                if not executable:
                    raise RuntimeError("lms CLI is unavailable")
                run_command([executable, "unload", config.model_id])
                start = time.perf_counter()
                load_output = run_command([executable, "load", MODEL_KEY, "--gpu", "max", "--context-length", "2048",
                                           "--parallel", "1", "--identifier", config.model_id, "--ttl", "3600"])
                report["model_load_wall_seconds"] = time.perf_counter() - start
                report["load_output"] = re.sub(r"\x1b\[[?0-9;]*[A-Za-z]", "", load_output)
            report["discovered_model_ids"] = client.models()
            if config.model_id not in report["discovered_model_ids"]:
                raise LMStudioError("model_unavailable", "Smoke model is not advertised")

            def probe(name, prompt, *, schema=None, system="Follow the user's instructions precisely."):
                result = client.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt}], schema=schema)
                row = {"name": name, "prompt": prompt, **asdict(result)}
                report["probes"].append(row)
                return row

            english = "Explain in one short English sentence what a packing checklist is."
            first = probe("english_first", english)
            if not re.search(r"[a-zA-Z]{3}", first["content"]) or re.search(r"[А-Яа-я]", first["content"]):
                raise ValueError("English probe did not produce English text")
            if reload_model:
                report["cold_load_plus_first_generation_seconds"] = report["model_load_wall_seconds"] + first["elapsed_seconds"]
            warm = [probe(f"english_warm_{i}", english)["elapsed_seconds"] for i in range(3)]
            report["warm_generation_seconds_median"] = statistics.median(warm)
            russian = probe("russian", "Объясни одним коротким предложением по-русски, зачем нужен список вещей перед поездкой.")
            if len(re.findall(r"[А-Яа-яЁё]+", russian["content"])) < 4:
                raise ValueError("Russian probe did not produce sufficient Russian text")
            instruction = probe("exact_instruction", "Reply with exactly READY. Do not add punctuation or other text.")
            if instruction["content"].strip() != "READY":
                raise ValueError("Exact instruction probe failed")
            probe("structured_json", "Return status ok, language ru and count 2 as JSON, and no other fields.", schema=JSON_SCHEMA)

            if with_e5:
                from rag.embeddings import E5Encoder
                from rag.index import LocalIndex
                from rag.retrieval import Retriever, TravelerProfile

                start = time.perf_counter()
                encoder = E5Encoder()
                retriever = Retriever(LocalIndex(), encoder=encoder)
                report["e5_load_seconds"] = time.perf_counter() - start
                profile = TravelerProfile("KGZ", "USA")
                query = "Passport requirements for a tourist visa application"
                # Retrieval results are never put into the LLM messages in Phase 4.
                retriever.search(query, profile, as_of=date(2026, 12, 2))
                start_event = threading.Event()
                interval = {}

                def generate():
                    interval["start"] = time.perf_counter()
                    start_event.set()
                    row = probe("concurrent_generation", "Write four numbered packing tips, each one short sentence.")
                    interval["end"] = time.perf_counter()
                    return row

                timings = []
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(generate)
                    if not start_event.wait(5):
                        raise RuntimeError("Generation worker did not start")
                    for _ in range(10):
                        start = time.perf_counter()
                        result = retriever.search(query, profile, as_of=date(2026, 12, 2))
                        end = time.perf_counter()
                        if result["status"] != "conditional_evidence":
                            raise ValueError("Concurrent E5 retrieval failed")
                        timings.append({"start": start, "end": end, "seconds": end - start,
                                        "record_ids": [r["record_id"] for r in result["results"]]})
                    future.result()
                overlap = sum(t["start"] < interval["end"] and t["end"] > interval["start"] for t in timings)
                if not overlap:
                    raise ValueError("No measured overlap between retrieval and generation")
                report["e5_concurrency"] = {"retrieval_count": len(timings), "overlapping_calls": overlap,
                    "retrieval_seconds_median": statistics.median(t["seconds"] for t in timings),
                    "retrieval_seconds_max": max(t["seconds"] for t in timings), "measurements": timings,
                    "generation_seconds": interval["end"] - interval["start"], "device": "cpu"}
            report["passed"] = True
        report["resources"] = sampler.summary()
    except (LMStudioError, ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
        report["error"] = error.as_dict() if isinstance(error, LMStudioError) else {"code": type(error).__name__, "message": str(error)}
        if "sampler" in locals():
            report["resources"] = sampler.summary()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "report": str(output), "error": report.get("error")}, ensure_ascii=False))
    return report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--reload-model", action="store_true", help="Unload/reload only the dedicated Phase 4 instance, without downloading")
    parser.add_argument("--with-e5", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    config = LMStudioConfig.from_env()
    config = replace(config, model_id=args.model or config.model_id, base_url=args.base_url or config.base_url)
    raise SystemExit(0 if run(config, reload_model=args.reload_model, with_e5=args.with_e5, output=args.output) else 1)


if __name__ == "__main__":
    main()
