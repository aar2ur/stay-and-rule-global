"""Separate, operator-gated Streamlit Community Cloud entrypoint."""
from pathlib import Path
import sys

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deploy.provision import ROOT, provision, provision_pilot_index
from rag.cloud_corpus import CLOUD_EXTERNAL_REVIEW
from rag.provider_config import read_settings


@st.cache_resource
def prepare():
    try:
        settings = st.secrets.to_dict()
    except FileNotFoundError:
        settings = {}
    if settings.get("PORTFOLIO_ENABLED") is not True:
        return False
    provider = read_settings(settings)
    if provider.provider != "gemini" or provider.corpus_profile != "cloud":
        return None
    sentiment_enabled = settings.get("PORTFOLIO_ENABLE_SENTIMENT") is True
    provision(*(str(settings.get(name, "")) for name in (
        "PORTFOLIO_GITHUB_REPOSITORY", "PORTFOLIO_GITHUB_ASSET_ID",
        "PORTFOLIO_GITHUB_READ_TOKEN", "PORTFOLIO_BUNDLE_SHA256",
    )), include_sentiment=sentiment_enabled)
    if (ROOT / CLOUD_EXTERNAL_REVIEW).exists():
        provision_pilot_index(*(str(settings.get(name, "")) for name in (
            "PORTFOLIO_GITHUB_REPOSITORY", "PORTFOLIO_PILOT_ASSET_ID",
            "PORTFOLIO_GITHUB_READ_TOKEN", "PORTFOLIO_PILOT_BUNDLE_SHA256",
        )))
    return {"sentiment_enabled": sentiment_enabled}


def run():
    try:
        ready = prepare()
    except Exception:
        # Never render upstream exceptions, credentials or signed redirect URLs.
        st.error("Verified portfolio assets are unavailable. Contact the operator.")
        return
    if not ready:
        st.info("Portfolio release is not enabled.")
        return

    from app import main

    main(**ready)


if __name__ == "__main__":
    run()
