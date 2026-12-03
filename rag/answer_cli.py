"""Complete RAG CLI; one inference service and one encoder per process."""
import argparse
import json
from datetime import date
from pathlib import Path

from rag.grounded import RAGRequest, get_default_service, preflight
from rag.lmstudio import LMStudioError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-tokenizer", action="store_true")
    parser.add_argument("--destination")
    parser.add_argument("--citizenship")
    parser.add_argument("--passport-type", default="ordinary")
    parser.add_argument("--purpose", default="tourism")
    parser.add_argument("--language", choices=["en", "ru"], default="en")
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--end-date", type=date.fromisoformat)
    parser.add_argument("--duration-days", type=int)
    parser.add_argument("--assessment-mode", choices=["general_rules", "personal"], default="general_rules")
    parser.add_argument("--additional-info", default="{}", help="JSON object; no arbitrary instruction fields")
    parser.add_argument("--question", default="")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.prepare_tokenizer:
        from rag.context_budget import download_tokenizer
        download_tokenizer()
        print(json.dumps({"tokenizer_prepared": True, "weights_downloaded": False}))
        return
    from rag.grounded import infer
    request = RAGRequest(args.destination, args.citizenship, args.question, args.passport_type, args.purpose,
                         args.language, args.start_date, args.end_date, args.duration_days, args.assessment_mode,
                         json.loads(args.additional_info))
    result = infer(request, as_of=args.as_of)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
