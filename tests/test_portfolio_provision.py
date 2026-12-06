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
