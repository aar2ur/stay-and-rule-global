"""Pinned, offline-after-download CPU E5 encoder; no generation model."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

MODEL_ID = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DIMENSION = 384
MAX_TOKENS = 512
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "data/processed/rag_models/e5-small"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_embeddings(vectors, *, rows: int, dimension: int = DIMENSION) -> np.ndarray:
    """Reject invalid vectors instead of silently normalizing corrupt data."""
    array = np.asarray(vectors)
    if array.dtype != np.float32 or array.shape != (rows, dimension):
        raise ValueError("Embedding shape or float32 dtype mismatch")
    if not np.isfinite(array).all() or not np.allclose(np.linalg.norm(array, axis=1), 1, atol=1e-5):
        raise ValueError("Embeddings must be finite and L2-normalized")
    return array


def download_model(path: Path = DEFAULT_MODEL) -> dict:
    """Download only safetensors and tokenizer/configuration files at one commit."""
    from huggingface_hub import model_info, snapshot_download

    info = model_info(MODEL_ID, revision=REVISION, files_metadata=True)
    if info.sha != REVISION or info.card_data.get("license") != "mit":
        raise ValueError("Unexpected model revision or license")
    path.mkdir(parents=True, exist_ok=True)
    snapshot_download(MODEL_ID, revision=REVISION, local_dir=path,
                      allow_patterns=["*.json", "*.safetensors", "*.model", "README.md", "LICENSE*"],
                      ignore_patterns=["onnx/*", "openvino/*"])
    files = {}
    for file in sorted(path.rglob("*")):
        if file.is_file() and ".cache" not in file.parts and file.name != "provenance.json":
            files[file.relative_to(path).as_posix()] = {
                "bytes": file.stat().st_size, "sha256": file_sha256(file)}
    # HF LFS hashes independently verify the downloaded weight payload.
    weights = next(item for item in info.siblings if item.rfilename == "model.safetensors")
    if weights.lfs and files["model.safetensors"]["sha256"] != weights.lfs.sha256:
        raise ValueError("Model weight hash does not match official repository")
    provenance = {"model_id": MODEL_ID, "revision": REVISION, "license": "MIT",
                  "repository": f"https://huggingface.co/{MODEL_ID}/tree/{REVISION}",
                  "files": files, "total_bytes": sum(item["bytes"] for item in files.values())}
    (path / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


class E5Encoder:
    """Prefixes are explicit for Russian and English alike; truncation is forbidden."""
    dimension = DIMENSION
    max_tokens = MAX_TOKENS

    def __init__(self, path: Path = DEFAULT_MODEL):
        import torch
        from sentence_transformers import SentenceTransformer

        provenance = json.loads((path / "provenance.json").read_text(encoding="utf-8"))
        if provenance["model_id"] != MODEL_ID or provenance["revision"] != REVISION:
            raise ValueError("Unpinned local model")
        for name, metadata in provenance["files"].items():
            file = (path / name).resolve()
            if not file.is_relative_to(path.resolve()) or file_sha256(file) != metadata["sha256"]:
                raise ValueError("Model file integrity failure")
        torch.manual_seed(42)
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        self.model = SentenceTransformer(str(path), device="cpu", local_files_only=True,
                                         trust_remote_code=False)
        self.model.eval()
        self.model.max_seq_length = MAX_TOKENS
        if self.model.get_embedding_dimension() != DIMENSION:
            raise ValueError("Unexpected E5 dimension")

    def token_count(self, text: str) -> int:
        return len(self.model.tokenizer.encode(text, add_special_tokens=True, truncation=False))

    def encode(self, texts: list[str], *, kind: str) -> np.ndarray:
        if kind not in {"query", "passage"} or not texts or any(not text.strip() for text in texts):
            raise ValueError("Nonempty texts and query/passage kind required")
        prefixed = [f"{kind}: {text}" for text in texts]
        if any(self.token_count(text) > MAX_TOKENS for text in prefixed):
            raise ValueError("Input exceeds tokenizer budget; refusing silent truncation")
        result = self.model.encode(prefixed, batch_size=8, convert_to_numpy=True,
                                   normalize_embeddings=True, show_progress_bar=False)
        return validate_embeddings(result.astype(np.float32), rows=len(texts))
