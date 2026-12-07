"""Install only the exact, reviewed files in the portfolio artifact manifest."""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import BadZipFile, ZipFile

from rag.cloud_corpus import CLOUD_PILOT_INDEX


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name("artifact_manifest.json")
SENTIMENT = "models/stay_rule_sentiment.joblib"
MAX_ARCHIVE_BYTES = 550 * 1024 * 1024
BLOCK_SIZE = 1024 * 1024
ASSET_HOSTS = {"release-assets.githubusercontent.com", "objects.githubusercontent.com"}


class ProvisionError(RuntimeError):
    """Safe to show without revealing credentials or signed download URLs."""


def artifact_manifest():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def checked_path(root, name):
    path = root / name
    if not path.is_relative_to(root) or path.resolve() != path:
        raise ProvisionError("Unexpected artifact path.")
    return path


def verify_files(root, manifest):
    for name, (size, digest) in manifest.items():
        path = checked_path(root, name)
        if not path.is_file() or path.stat().st_size != size:
            raise ProvisionError("An artifact is missing or has an unexpected size.")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ProvisionError("Artifact checksum mismatch.")


def stage_archive(archive, stage, manifest):
    """Extract exact regular-file members without honoring ZIP paths or modes."""
    with ZipFile(archive) as bundle:
        members = bundle.infolist()
        if len(members) != len(manifest) or {item.filename for item in members} != set(manifest):
            raise ProvisionError("Unexpected archive member list.")
        for info in members:
            size, digest = manifest[info.filename]
            if info.file_size != size:
                raise ProvisionError("Unexpected archive member size.")
            target = checked_path(stage, info.filename)
            target.parent.mkdir(parents=True, exist_ok=True)
            seen = 0
            actual = hashlib.sha256()
            with bundle.open(info) as source, target.open("xb") as output:
                while block := source.read(BLOCK_SIZE):
                    seen += len(block)
                    if seen > size:
                        raise ProvisionError("Archive member exceeds its expected size.")
                    actual.update(block)
                    output.write(block)
            if seen != size or actual.hexdigest() != digest:
                raise ProvisionError("Archive member verification failed.")


def download_bundle(path, repo, asset_id, token, digest):
    import httpx

    if (not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo)
            or any(part in {".", ".."} for part in repo.split("/"))):
        raise ProvisionError("Invalid release repository configuration.")
    if not re.fullmatch(r"[1-9][0-9]{0,19}", asset_id):
        raise ProvisionError("Invalid release asset ID configuration.")
    # GitHub installation tokens may be stateless JWTs. Allow their dotted
    # syntax while rejecting whitespace, control characters and header injection.
    if not re.fullmatch(r"[A-Za-z0-9_.-]{10,4096}", token):
        raise ProvisionError("Missing or malformed release credential configuration.")
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ProvisionError("Invalid archive SHA-256 configuration.")
    # HTTP logs may otherwise include the signed, temporarily usable asset URL.
    for name in {"httpx", "httpcore", *logging.Logger.manager.loggerDict.copy()}:
        if name in {"httpx", "httpcore"} or name.startswith(("httpx.", "httpcore.")):
            logging.getLogger(name).disabled = True

    headers = {"Accept": "application/octet-stream", "Authorization": f"Bearer {token}"}
    url = f"https://api.github.com/repos/{repo}/releases/assets/{asset_id}"
    stage = "Release API"
    try:
        with httpx.Client(timeout=30, follow_redirects=False, trust_env=False) as client:
            with client.stream("GET", url, headers=headers) as response:
                if response.status_code == 200:
                    if "json" in response.headers.get("Content-Type", "").split(";", 1)[0].lower():
                        raise ProvisionError("Release API returned JSON instead of archive bytes (HTTP 200).")
                    write_bundle(response, path, digest)
                    return
                if response.status_code != 302:
                    raise ProvisionError(f"Release API rejected the asset request (HTTP {response.status_code}).")
                redirect = urlsplit(response.headers.get("Location", ""))
                if redirect.scheme != "https" or redirect.netloc not in ASSET_HOSTS:
                    raise ProvisionError("Release API redirected outside the approved asset hosts (HTTP 302).")
            # Never forward the GitHub token to the signed asset URL.
            stage = "Signed asset download"
            with client.stream("GET", redirect.geturl()) as response:
                if response.status_code != 200:
                    raise ProvisionError(f"Signed asset download failed (HTTP {response.status_code}).")
                if "json" in response.headers.get("Content-Type", "").split(";", 1)[0].lower():
                    raise ProvisionError("Signed asset download returned JSON instead of archive bytes (HTTP 200).")
                write_bundle(response, path, digest)
    except httpx.TimeoutException:
        raise ProvisionError(f"{stage} timed out.") from None
    except httpx.HTTPError:
        raise ProvisionError(f"{stage} failed at the HTTP transport layer.") from None
    except OSError:
        raise ProvisionError("Could not write the downloaded artifact to temporary storage.") from None
    except (httpx.InvalidURL, ValueError):
        raise ProvisionError(f"{stage} returned invalid download information.") from None


def write_bundle(response, path, digest):
    seen = 0
    actual = hashlib.sha256()
    with path.open("xb") as output:
        for block in response.iter_bytes(BLOCK_SIZE):
            seen += len(block)
            if seen > MAX_ARCHIVE_BYTES:
                raise ProvisionError("Artifact bundle exceeds its size limit.")
            actual.update(block)
            output.write(block)
    if actual.hexdigest() != digest:
        raise ProvisionError("Artifact bundle checksum mismatch.")


def provision(repo, asset_id, token, digest, *, include_sentiment=True):
    manifest = artifact_manifest()
    if not include_sentiment:
        manifest.pop(SENTIMENT, None)
    _provision_files(repo, asset_id, token, digest, manifest)


def provision_pilot_index(repo, asset_id, token, digest):
    manifest = json.loads(Path(__file__).with_name("pilot_index_manifest.json").read_text(encoding="utf-8"))
    expected = {f"{CLOUD_PILOT_INDEX}/{name}" for name in ("manifest.json", "vectors.npy", "evidence.sqlite3")}
    if set(manifest) != expected:
        raise ProvisionError("Unexpected pilot index manifest membership.")
    _provision_files(repo, asset_id, token, digest, manifest)


def _provision_files(repo, asset_id, token, digest, manifest):
    try:
        verify_files(ROOT, manifest)
        return
    except ProvisionError:
        pass

    with TemporaryDirectory(prefix=".portfolio-", dir=ROOT) as temp:
        temp = Path(temp).resolve()
        archive = temp / "assets.zip"
        stage = temp / "stage"
        download_bundle(archive, repo, asset_id, token, digest)
        try:
            stage_archive(archive, stage, manifest)
            targets = {name: checked_path(ROOT, name) for name in manifest}
            for name, target in targets.items():
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / name, target)
            verify_files(ROOT, manifest)
        except ProvisionError:
            raise
        except BadZipFile:
            raise ProvisionError("Verified download is not a readable ZIP archive.") from None
        except OSError:
            raise ProvisionError("Artifact extraction or installation encountered a filesystem error.") from None
        except (ValueError, RuntimeError):
            raise ProvisionError("Artifact extraction or installation failed.") from None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--without-sentiment", action="store_true")
    args = parser.parse_args()
    manifest = artifact_manifest()
    if args.without_sentiment:
        manifest.pop(SENTIMENT)
    verify_files(ROOT, manifest)
    print("Portfolio artifact manifest verified (local only).")
