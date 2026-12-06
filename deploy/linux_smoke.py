"""CPU release smoke: real public E5; no project joblibs or outbound Gemini."""

import argparse
from datetime import date
from importlib.metadata import version
from pathlib import Path
import platform
from unittest.mock import Mock, patch

from bs4 import BeautifulSoup
import numpy as np
from streamlit.testing.v1 import AppTest
import torch
import xgboost

import app
from nlp.sentiment import analyze_reviews
from rag.embeddings import E5Encoder
from rag.gemini import GeminiClient, GeminiTokenCounter
from rag.grounded import CONFIG, RAGRequest, RAGService
from rag.index import LocalIndex, build_index
from rag.retrieval import Retriever


def smoke(model_path, index_path):
    startup = AppTest.from_file(Path(__file__).with_name("streamlit_app.py")).run()
    assert not startup.exception and startup.info[0].value == "Portfolio release is not enabled."
    assert len(BeautifulSoup(app.read_markup(), "html.parser").select('[role="tab"]')) == 4
    prediction = {"status": "ok", "label": "positive", "confidence": 0.9}
    with patch("nlp.sentiment.predict_sentiment", return_value=prediction):
        assert analyze_reviews(["Synthetic review"] * 10, model_loader=object)["score"] == 100

    reviewed = date(2026, 12, 6)
    encoder = E5Encoder(model_path)
    build_index(index_path, encoder, as_of=reviewed, profile="cloud")
    index = LocalIndex(index_path, profile="cloud")
    assert all(c["record"]["rights"]["external_processing"] is False for c in index.chunks)
    sdk = Mock()
    client = GeminiClient(sdk_client=sdk)
    config = dict(CONFIG, provider="gemini", model_id=client.config.model_id, temperature=client.config.temperature,
                  output_tokens=client.config.max_tokens, timeout_seconds=client.config.timeout_seconds)
    service = RAGService(Retriever(index, encoder=encoder), client, GeminiTokenCounter(client), config=config)
    visa = service.answer(RAGRequest("FRA", "KGZ", "Is a visa required?"), as_of=reviewed)
    assert visa["visa_outcome"] == "visa_required" and visa["citations"]
    passport = service.answer(RAGRequest("PRT", "USA", "What is the short-stay passport validity rule?"), as_of=reviewed)
    assert passport["reason"] == "external_evidence_not_approved"
    sdk.models.count_tokens.assert_not_called()
    sdk.models.generate_content.assert_not_called()
    with (
        patch.object(app, "price_result", return_value={"adjusted_adr": 123.0}),
        patch.object(app, "rag_result", return_value=passport),
    ):
        combined = app.combined_result({})
    assert combined["price"]["adjusted_adr"] == 123.0 and combined["rag"] == passport
    print("Public E5/index, deterministic RAG, provider refusal and synthetic workflows passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    assert platform.system() == "Linux" and platform.machine() == "x86_64"
    assert torch.version.cuda is None and not xgboost.build_info()["USE_CUDA"]
    assert version("xgboost-cpu") == "3.4.1"
    assert xgboost.DMatrix(np.ones((1, 2), dtype=np.float32)).num_col() == 2
    smoke(args.model, args.index)


if __name__ == "__main__":
    main()
