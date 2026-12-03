"""Pinned Qwen tokenizer, fixed text-chat serialization, and explicit safety reserve."""
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = ROOT / "data/processed/rag_phase5/qwen_tokenizer"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
FILES = {
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "tokenizer_config.json": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
}


def download_tokenizer(path: Path = DEFAULT_TOKENIZER):
    """Fetch about 11.4 MB of tokenizer data, never weights or remote code."""
    import httpx

    path.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=30, follow_redirects=True) as client:
        for name, expected in FILES.items():
            response = client.get(f"https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/resolve/{REVISION}/{name}")
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != expected:
                raise ValueError("Pinned tokenizer checksum mismatch")
            (path / name).write_bytes(response.content)


class QwenTokenCounter:
    def __init__(self, path: Path = DEFAULT_TOKENIZER):
        for name, expected in FILES.items():
            if hashlib.sha256((path / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Tokenizer is missing or inconsistent")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))

    def count(self, messages: list[dict]) -> int:
        # Verified text-only Qwen 2507 template; no tools or thinking prefix.
        serialized = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        serialized += "<|im_start|>assistant\n"
        return len(self.tokenizer.encode(serialized, add_special_tokens=False).ids)

    def budget(self, messages, config) -> dict:
        prompt = self.count(messages)
        return {"tokenizer_prompt_tokens": prompt, "margin_tokens": config["prompt_margin_tokens"],
                "reserved_output_tokens": config["output_tokens"], "context_limit": config["context_tokens"],
                "fits": prompt + config["prompt_margin_tokens"] + config["output_tokens"] <= config["context_tokens"]}
