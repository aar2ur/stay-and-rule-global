"""Inspectable SQLite metadata and NumPy vectors, tied to exact corpus bytes."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import numpy as np

from rag.corpus import ROOT, read_jsonl, validate_answer_readiness, validate_corpus, verify_manifest
from rag.cloud_corpus import CLOUD_COVERAGE, CLOUD_EXTERNAL_REVIEW, CLOUD_PILOT_INDEX, CLOUD_SOURCE, load_cloud, load_cloud_coverage
from rag.embeddings import DIMENSION, MAX_TOKENS, MODEL_ID, REVISION, validate_embeddings

DEFAULT_INDEX = ROOT / "data/processed/rag_index"
CLOUD_INDEX = ROOT / "data/processed/rag_index_cloud_v1"
INDEX_PATHS = {"academic": DEFAULT_INDEX, "cloud": CLOUD_INDEX}
FORMAT_VERSION = 1
COVERAGE_VECTORS = "cloud_corpus/coverage_vectors_v1.json"
COVERAGE_VECTORS_SHA256 = "91f47121ee3b53da74874af15a51476efe3972d1ae7fdbb17e34c78310bdd176"


def default_index(profile: str, root: Path = ROOT) -> Path:
    if profile == "cloud" and (root / CLOUD_EXTERNAL_REVIEW).exists():
        return root / CLOUD_PILOT_INDEX
    return INDEX_PATHS[profile]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def corpus_hashes(root: Path = ROOT, *, profile: str = "academic") -> dict:
    if profile == "cloud":
        hashes = {CLOUD_SOURCE: digest(root / CLOUD_SOURCE)}
        if (root / CLOUD_EXTERNAL_REVIEW).exists():
            hashes[CLOUD_EXTERNAL_REVIEW] = digest(root / CLOUD_EXTERNAL_REVIEW)
        return hashes
    if profile != "academic":
        raise ValueError("Unknown corpus profile")
    # Evaluation files are deliberately not consumed, hashed or used by indexing.
    paths = [root / "documents/document.schema.json", root / "documents/source_registry.json"]
    paths += sorted((root / "documents/corpus").glob("*.jsonl"))
    return {p.relative_to(root).as_posix(): digest(p) for p in paths}


def load_sources(root: Path = ROOT) -> dict:
    return {s["id"]: s for s in json.loads((root / "documents/source_registry.json").read_text(encoding="utf-8"))["sources"]}


def load_records(root: Path = ROOT, *, profile: str = "academic") -> list[dict]:
    if profile == "cloud":
        return load_cloud(root)[0]
    if profile != "academic":
        raise ValueError("Unknown corpus profile")
    records = [r for p in sorted((root / "documents/corpus").glob("*.jsonl")) for r in read_jsonl(p)]
    registry = json.loads((root / "documents/source_registry.json").read_text(encoding="utf-8"))
    schema = json.loads((root / "documents/document.schema.json").read_text(encoding="utf-8"))
    validate_corpus(records, registry["sources"], schema)
    return records


def passage(record: dict) -> str:
    """Keep the entire reviewed rule and all qualifications in the same unit."""
    scope = record["scope"]
    fields = [record["content"]["text"], "Topics: " + ", ".join(record["topics"])]
    for key in ("conditions", "exceptions", "unsupported_cases"):
        fields.append(key + ": " + " | ".join(scope[key]))
    return "\n".join(fields)


def make_chunks(records: list[dict], encoder, *, as_of: date) -> list[dict]:
    """Atomic bounded claims: reject oversize instead of separating exceptions."""
    chunks, seen = [], set()
    for record in sorted(records, key=lambda item: item["id"]):
        if record["id"] in seen:
            raise ValueError("Duplicate evidence ID")
        seen.add(record["id"])
        if not record["answer_eligible"]:
            continue
        try:
            validate_answer_readiness(record, as_of=as_of)
        except ValueError:
            continue
        text = passage(record)
        tokens = encoder.token_count("passage: " + text)
        if tokens > encoder.max_tokens:
            raise ValueError(f"Atomic claim exceeds budget: {record['id']}")
        identity = hashlib.sha256(canonical({"record": record, "text": text, "chunker": "atomic-claim-v1"}).encode()).hexdigest()
        chunks.append({"chunk_id": record["id"] + ":" + identity[:16], "record_id": record["id"],
                       "text": text, "tokens": tokens, "record": record})
    if not chunks:
        raise ValueError("No current answer-eligible evidence")
    return chunks


def dependency_versions() -> dict:
    return {name: importlib.metadata.version(name) for name in
            ("numpy", "scikit-learn", "sentence-transformers", "torch", "transformers", "tokenizers", "huggingface-hub")}


def build_index(path: Path, encoder, *, as_of: date, root: Path = ROOT, profile: str = "academic") -> dict:
    if path.resolve() == (root / CLOUD_PILOT_INDEX).resolve() and (
            profile != "cloud" or not (root / CLOUD_EXTERNAL_REVIEW).is_file()):
        raise ValueError("Pilot index requires the cloud profile and review sidecar")
    if profile == "cloud" and (root / CLOUD_EXTERNAL_REVIEW).exists() and path.resolve() == CLOUD_INDEX.resolve():
        raise ValueError("Cannot overwrite the original cloud index with pilot evidence")
    if any(path.resolve() == other.resolve() for name, other in INDEX_PATHS.items() if name != profile):
        raise ValueError("Cannot build into another profile's index directory")
    if path.exists() and any(path.iterdir()):
        raise ValueError("Index output must be empty; use a new directory for rebuilding")
    before = corpus_hashes(root, profile=profile)
    chunks = make_chunks(load_records(root, profile=profile), encoder, as_of=as_of)
    vectors = encoder.encode([c["text"] for c in chunks], kind="passage")
    validate_embeddings(vectors, rows=len(chunks))
    if before != corpus_hashes(root, profile=profile):
        raise ValueError("Corpus changed during build")
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "vectors.npy", vectors, allow_pickle=False)
    with closing(sqlite3.connect(path / "evidence.sqlite3")) as db:
        db.execute("CREATE TABLE chunks (position INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL, record_id TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)")
        db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?)",
                       [(i, c["chunk_id"], c["record_id"], canonical(c)) for i, c in enumerate(chunks)])
        db.commit()
    manifest = {"format_version": FORMAT_VERSION, "built_as_of": str(as_of), "rows": len(chunks),
                "dimension": DIMENSION, "dtype": "float32", "normalization": "L2", "model_id": MODEL_ID,
                "model_revision": REVISION, "corpus_hashes": before, "dependencies": dependency_versions(),
                "chunking": "atomic-claim-v1", "max_tokens": encoder.max_tokens,
                "files": {name: digest(path / name) for name in ("vectors.npy", "evidence.sqlite3")}}
    if profile == "cloud":
        manifest["profile"] = profile
    # Manifest is written last: interrupted builds cannot be read as complete indexes.
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_coverage_vectors(encoder, *, root: Path = ROOT) -> dict:
    records, _ = load_cloud_coverage(root)
    chunks = make_chunks(records, encoder, as_of=max(date.fromisoformat(r["retrieved_at"]) for r in records))
    vectors = encoder.encode([c["text"] for c in chunks], kind="passage")
    validate_embeddings(vectors, rows=len(chunks))
    return {"revision": REVISION, "corpus_sha256": digest(root / CLOUD_COVERAGE),
            "rows": [[c["chunk_id"], c["tokens"], vector.tolist()] for c, vector in zip(chunks, vectors, strict=True)]}


def extend_cloud_index(index, *, root: Path = ROOT):
    """Append only the reviewed local rows to the already verified cloud index."""
    if index.profile != "cloud":
        raise ValueError("Coverage supplement requires a verified cloud index")
    corpus_digest = digest(root / CLOUD_COVERAGE)
    if digest(root / COVERAGE_VECTORS) != COVERAGE_VECTORS_SHA256:
        raise ValueError("Coverage vector checksum mismatch")
    artifact = json.loads((root / COVERAGE_VECTORS).read_bytes())
    if artifact["revision"] != REVISION or artifact["corpus_sha256"] != corpus_digest:
        raise ValueError("Coverage vectors do not match the reviewed corpus and encoder")
    records, sources = load_cloud_coverage(root)
    if set(index.sources) & set(sources) or set(c["record_id"] for c in index.chunks) & {r["id"] for r in records}:
        raise ValueError("Coverage supplement overlaps the base index")
    chunks, vectors = [], []
    for record, (chunk_id, tokens, vector) in zip(sorted(records, key=lambda r: r["id"]), artifact["rows"], strict=True):
        validate_answer_readiness(record, as_of=date.fromisoformat(record["retrieved_at"]))
        passage_text = passage(record)
        identity = hashlib.sha256(canonical({"record": record, "text": passage_text, "chunker": "atomic-claim-v1"}).encode()).hexdigest()
        if chunk_id != record["id"] + ":" + identity[:16] or type(tokens) is not int or not 1 <= tokens <= MAX_TOKENS:
            raise ValueError("Invalid coverage vector binding")
        chunks.append({"chunk_id": chunk_id, "record_id": record["id"], "text": passage_text, "tokens": tokens, "record": record})
        vectors.append(vector)
    extra = validate_embeddings(np.asarray(vectors, dtype=np.float32), rows=len(records))
    index.vectors = np.concatenate((index.vectors, extra))
    index.chunks.extend(chunks)
    index.sources = {**index.sources, **sources}
    index.manifest = dict(index.manifest, rows=len(index.chunks), corpus_hashes={
        **index.manifest["corpus_hashes"], CLOUD_COVERAGE: corpus_digest, COVERAGE_VECTORS: digest(root / COVERAGE_VECTORS),
    })
    return index


class LocalIndex:
    def __init__(self, path: Path | None = None, *, root: Path = ROOT, profile: str = "academic"):
        if profile not in INDEX_PATHS:
            raise ValueError("Unknown corpus profile")
        path = path if path is not None else default_index(profile, root)
        self.profile = profile
        try:
            self.manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
            m = self.manifest
            if not isinstance(m["rows"], int) or not 1 <= m["rows"] <= 100000:
                raise ValueError("Invalid index row count")
            if (m["format_version"], m["model_id"], m["model_revision"], m["dimension"], m["dtype"], m["normalization"], m["chunking"], m["max_tokens"]) != (FORMAT_VERSION, MODEL_ID, REVISION, DIMENSION, "float32", "L2", "atomic-claim-v1", 512):
                raise ValueError("Index configuration mismatch")
            if m.get("profile", "academic") != profile:
                raise ValueError("Index corpus profile mismatch")
            if m["corpus_hashes"] != corpus_hashes(root, profile=profile):
                raise ValueError("Index corpus is stale")
            if m["dependencies"] != dependency_versions():
                raise ValueError("Index dependency versions differ; rebuild in the locked environment")
            if set(m["files"]) != {"vectors.npy", "evidence.sqlite3"}:
                raise ValueError("Incomplete index manifest")
            verify_manifest(path, {"files": m["files"]})
            self.vectors = np.load(path / "vectors.npy", allow_pickle=False)
            validate_embeddings(self.vectors, rows=m["rows"])
            uri = (path / "evidence.sqlite3").resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("SQLite integrity check failed")
                rows = db.execute("SELECT position,chunk_id,record_id,payload FROM chunks ORDER BY position").fetchall()
            if len(rows) != m["rows"] or [r[0] for r in rows] != list(range(m["rows"])):
                raise ValueError("Vector mapping mismatch")
            self.chunks = []
            records, self.sources = load_cloud(root) if profile == "cloud" else (load_records(root), load_sources(root))
            originals = {r["id"]: r for r in records}
            for _, chunk_id, record_id, payload in rows:
                c = json.loads(payload)
                if c["chunk_id"] != chunk_id or c["record_id"] != record_id or c["record"] != originals[record_id] or c["text"] != passage(originals[record_id]):
                    raise ValueError("SQLite payload does not match canonical evidence")
                expected = hashlib.sha256(canonical({"record": c["record"], "text": c["text"], "chunker": "atomic-claim-v1"}).encode()).hexdigest()
                if chunk_id != record_id + ":" + expected[:16]:
                    raise ValueError("Stable chunk ID mismatch")
                validate_answer_readiness(c["record"], as_of=date.fromisoformat(m["built_as_of"]))
                self.chunks.append(c)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
            raise ValueError(f"Missing, corrupt or inconsistent RAG index: {error}") from error
