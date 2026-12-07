"""Run with python -m rag.cli; no dependency on the Streamlit application."""
import argparse
import json
from datetime import date
from pathlib import Path

from rag.embeddings import DEFAULT_MODEL, E5Encoder, download_model
from rag.index import INDEX_PATHS, LocalIndex, build_index, default_index
from rag.retrieval import Retriever, TravelerProfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["download-model", "build", "verify", "search"])
    parser.add_argument("--profile", choices=INDEX_PATHS, default="academic")
    parser.add_argument("--index", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--method", choices=["tfidf", "dense"], default="dense")
    parser.add_argument("--destination")
    parser.add_argument("--citizenship")
    parser.add_argument("--passport-type", default="ordinary")
    parser.add_argument("--purpose", default="tourism")
    parser.add_argument("--trip-date", type=date.fromisoformat)
    parser.add_argument("--mode", choices=["general_rules", "personal"], default="general_rules")
    parser.add_argument("--query", default="")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    index_path = args.index if args.index is not None else default_index(args.profile)
    if args.command == "download-model":
        result = download_model(args.model)
    elif args.command == "build":
        result = build_index(index_path, E5Encoder(args.model), as_of=args.as_of, profile=args.profile)
    elif args.command == "verify":
        result = LocalIndex(index_path, profile=args.profile).manifest
    else:
        index = LocalIndex(index_path, profile=args.profile)
        encoder = E5Encoder(args.model) if args.method == "dense" else None
        retriever = Retriever(index, encoder=encoder)
        profile = TravelerProfile(args.destination, args.citizenship, args.passport_type, args.purpose,
                                  args.trip_date, args.mode)
        result = retriever.search(args.query, profile, method=args.method, k=args.k, as_of=args.as_of)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
