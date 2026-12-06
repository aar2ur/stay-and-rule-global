"""Release provisioning tests never contact GitHub or deserialize a model."""
import hashlib
from types import SimpleNamespace
from zipfile import ZipFile

import httpx
import pytest

from deploy import provision


CONTENT = b"test asset"
DIGEST = hashlib.sha256(CONTENT).hexdigest()
NAME = "models/example.joblib"
MANIFEST = {NAME: [len(CONTENT), DIGEST]}


@pytest.mark.parametrize("member,payload,ok", [
    (NAME, CONTENT, True),
    (NAME, b"bad bytes!", False),
    ("../outside", CONTENT, False),
    ("/absolute", CONTENT, False),
])
def test_archive_verification(tmp_path, member, payload, ok):
    archive = tmp_path / "bundle.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr(member, payload)
    stage = tmp_path / "stage"
    if ok:
        provision.stage_archive(archive, stage, MANIFEST)
        provision.verify_files(stage, MANIFEST)
    else:
        with pytest.raises(provision.ProvisionError):
            provision.stage_archive(archive, stage, MANIFEST)
        assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize("host,valid", [("release-assets.githubusercontent.com", True), ("example.invalid", False)])
def test_redirect_does_not_forward_token(tmp_path, monkeypatch, host, valid):
    seen = []
    client = httpx.Client

    def transport(request):
        seen.append(request)
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"Location": f"https://{host}/signed"})
        return httpx.Response(200, content=CONTENT)

    monkeypatch.setattr(httpx, "Client", lambda **options: client(transport=httpx.MockTransport(transport), **options))
    path = tmp_path / "asset"
    arguments = path, "owner/repo", "123", "fake_offline_key", DIGEST
    if valid:
        provision.download_bundle(*arguments)
        assert path.read_bytes() == CONTENT
        assert len(seen) == 2 and "authorization" not in seen[1].headers
    else:
        with pytest.raises(provision.ProvisionError, match="approved asset"):
            provision.download_bundle(*arguments)
        assert len(seen) == 1 and not path.exists()
    assert seen[0].headers["Authorization"] == "Bearer fake_offline_key"


def test_bundle_digest_mismatch(tmp_path):
    with pytest.raises(provision.ProvisionError, match="checksum mismatch"):
        provision.write_bundle(httpx.Response(200, content=b"other"), tmp_path / "asset", DIGEST)


def test_verified_install_and_offline_reuse(tmp_path, monkeypatch):
    monkeypatch.setattr(provision, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(provision, "artifact_manifest", lambda: MANIFEST)
    attempts = []

    def fake_download(path, *args):
        attempts.append(True)
        with ZipFile(path, "w") as bundle:
            bundle.writestr(NAME, CONTENT)

    monkeypatch.setattr(provision, "download_bundle", fake_download)
    provision.provision("", "", "", "")
    provision.provision("", "", "", "")
    provision.verify_files(tmp_path, MANIFEST)
    assert len(attempts) == 1


def test_unapproved_entrypoint_does_not_provision(monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    def forbidden(*args):
        pytest.fail("Disabled deployment must not provision")

    monkeypatch.setattr(provision, "provision", forbidden)
    monkeypatch.setattr(st, "secrets", SimpleNamespace(to_dict=lambda: {}))
    app = AppTest.from_file(provision.ROOT / "deploy/streamlit_app.py").run()
    assert not app.exception
    assert app.info[0].value == "Portfolio release is not enabled."


@pytest.mark.parametrize("profile,sentiment", [(None, False), ("academic", False), ("cloud", False), ("cloud", True)])
def test_entrypoint_requires_explicit_cloud_profile(monkeypatch, profile, sentiment):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import app as workspace

    monkeypatch.delenv("RAG_CORPUS_PROFILE", raising=False)
    monkeypatch.delenv("RAG_PROVIDER", raising=False)
    settings = {"PORTFOLIO_ENABLED": True, "RAG_PROVIDER": "gemini", "PORTFOLIO_ENABLE_SENTIMENT": sentiment}
    if profile is not None:
        settings["RAG_CORPUS_PROFILE"] = profile
    monkeypatch.setattr(st, "secrets", SimpleNamespace(to_dict=lambda: settings))
    calls = []
    monkeypatch.setattr(provision, "provision", lambda *args, **kw: calls.append(("provision", kw)))
    monkeypatch.setattr(workspace, "main", lambda **kw: calls.append(("main", kw)))
    st.cache_resource.clear()
    try:
        browser = AppTest.from_file(provision.ROOT / "deploy/streamlit_app.py").run()
    finally:
        st.cache_resource.clear()
    assert not browser.exception
    assert calls == ([("provision", {"include_sentiment": sentiment}),
                      ("main", {"sentiment_enabled": sentiment})] if profile == "cloud" else [])


def test_portfolio_manifest_exclusively_pins_cloud_index():
    index_members = {name for name in provision.artifact_manifest()
                     if name.startswith("data/processed/rag_index")}
    assert index_members == {f"data/processed/rag_index_cloud_v1/{name}"
                             for name in ("manifest.json", "evidence.sqlite3", "vectors.npy")}


def test_no_nlp_bundle_reuses_verified_ml_without_sentiment(tmp_path, monkeypatch):
    monkeypatch.setattr(provision, "ROOT", tmp_path.resolve())
    monkeypatch.setattr(provision, "artifact_manifest", lambda: {**MANIFEST, provision.SENTIMENT: [1, DIGEST]})
    monkeypatch.setattr(provision, "download_bundle", lambda *args: pytest.fail("No download expected"))
    path = tmp_path / NAME
    path.parent.mkdir()
    path.write_bytes(CONTENT)
    provision.provision("", "", "", "", include_sentiment=False)


def test_disabled_review_submission_never_loads_model(monkeypatch):
    import app
    from bs4 import BeautifulSoup

    markup = BeautifulSoup(app.read_markup(False), "html.parser")
    assert not markup.select("#tab-review, #view-review")
    assert len(markup.select('[role="tab"]')) == 3
    monkeypatch.setattr(app.st, "session_state", {app.COMPONENT_KEY: {
        "submit": {"kind": "review", "fields": {"reviews": ["synthetic"]}}}})
    monkeypatch.setattr(app, "review_batch_result", lambda *args: pytest.fail("NLP must stay disabled"))
    app.handle_submit(sentiment_enabled=False)
