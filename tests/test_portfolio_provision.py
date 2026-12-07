"""Release provisioning tests never contact GitHub or deserialize a model."""
import hashlib
from types import SimpleNamespace
from unittest.mock import Mock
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


@pytest.mark.parametrize("filename", ["default.portfolio-phase12-10-full.zip", "portfolio-phase12-10-full.zip"])
def test_dotted_installation_token_and_asset_rename(tmp_path, monkeypatch, filename):
    token = "ghs_12345_eyMock." + "a" * 540 + ".signature"
    client = httpx.Client

    def transport(request):
        assert request.url.path == "/repos/owner/repo/releases/assets/123"
        assert request.headers["Authorization"] == f"Bearer {token}"
        return httpx.Response(200, content=CONTENT, headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(transport), **kw))
    provision.download_bundle(tmp_path / "archive", "owner/repo", "123", token, DIGEST)
    assert (tmp_path / "archive").read_bytes() == CONTENT


@pytest.mark.parametrize("api_status,asset_status,expected", [
    (401, None, "Release API rejected the asset request (HTTP 401)."),
    (403, None, "Release API rejected the asset request (HTTP 403)."),
    (404, None, "Release API rejected the asset request (HTTP 404)."),
    (200, None, "Release API returned JSON instead of archive bytes (HTTP 200)."),
    (302, 403, "Signed asset download failed (HTTP 403)."),
])
def test_download_diagnostic_does_not_expose_response(tmp_path, monkeypatch, api_status, asset_status, expected):
    client = httpx.Client
    requests = []

    def transport(request):
        requests.append(request)
        if request.url.host != "api.github.com":
            assert "authorization" not in request.headers
            return httpx.Response(asset_status, text="private response body")
        if api_status == 302:
            return httpx.Response(302, headers={"Location": "https://release-assets.githubusercontent.com/asset?signature=private"})
        return httpx.Response(api_status, json={"message": "private response body"})

    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(transport), **kw))
    with pytest.raises(provision.ProvisionError) as caught:
        provision.download_bundle(tmp_path / "archive", "owner/repo", "123", "fake_private_token", DIGEST)
    assert str(caught.value) == expected
    assert len(requests) == (2 if api_status == 302 else 1)


def test_malformed_token_never_reaches_http(tmp_path, monkeypatch):
    client = Mock()
    monkeypatch.setattr(httpx, "Client", client)
    with pytest.raises(provision.ProvisionError, match="credential configuration") as caught:
        provision.download_bundle(tmp_path / "archive", "owner/repo", "123", "token-with\r\nheader", DIGEST)
    client.assert_not_called()
    assert "token-with" not in str(caught.value)


def test_signed_asset_timeout_does_not_expose_url(tmp_path, monkeypatch):
    client = httpx.Client

    def transport(request):
        if request.url.host == "api.github.com":
            return httpx.Response(302, headers={"Location": "https://release-assets.githubusercontent.com/asset?secret=private"})
        raise httpx.ReadTimeout(str(request.url), request=request)

    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(transport), **kw))
    with pytest.raises(provision.ProvisionError) as caught:
        provision.download_bundle(tmp_path / "archive", "owner/repo", "123", "fake_private_token", DIGEST)
    assert str(caught.value) == "Signed asset download timed out."
    assert caught.value.__suppress_context__


def test_download_size_is_bounded_before_checksum(tmp_path, monkeypatch):
    monkeypatch.setattr(provision, "MAX_ARCHIVE_BYTES", len(CONTENT) - 1)
    with pytest.raises(provision.ProvisionError, match="exceeds its size limit"):
        provision.write_bundle(httpx.Response(200, content=CONTENT), tmp_path / "asset", DIGEST)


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
    monkeypatch.setattr(provision, "provision_pilot_index", lambda *args: calls.append(("pilot", {})))
    monkeypatch.setattr(workspace, "main", lambda **kw: calls.append(("main", kw)))
    st.cache_resource.clear()
    try:
        browser = AppTest.from_file(provision.ROOT / "deploy/streamlit_app.py").run()
    finally:
        st.cache_resource.clear()
    assert not browser.exception
    assert calls == ([("provision", {"include_sentiment": sentiment}), ("pilot", {}),
                      ("main", {"sentiment_enabled": sentiment})] if profile == "cloud" else [])


def test_portfolio_manifest_exclusively_pins_cloud_index():
    index_members = {name for name in provision.artifact_manifest()
                     if name.startswith("data/processed/rag_index")}
    assert index_members == {f"data/processed/rag_index_cloud_v1/{name}"
                             for name in ("manifest.json", "evidence.sqlite3", "vectors.npy")}


def test_pilot_provision_is_index_only_and_disjoint_from_base(monkeypatch):
    install = Mock()
    monkeypatch.setattr(provision, "_provision_files", install)
    provision.provision_pilot_index("owner/repo", "123", "test_token", DIGEST)
    repo, asset_id, _, _, manifest = install.call_args.args
    assert (repo, asset_id) == ("owner/repo", "123")
    assert set(manifest).isdisjoint(provision.artifact_manifest())
    assert set(manifest) == {f"{provision.CLOUD_PILOT_INDEX}/{name}"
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
