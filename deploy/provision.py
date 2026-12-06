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
            or any(part in {".", ".."} for part in repo.split("/"))
            or not re.fullmatch(r"[1-9][0-9]{0,19}", asset_id)
            or not re.fullmatch(r"[A-Za-z0-9_-]{10,512}", token)
            or not re.fullmatch(r"[a-f0-9]{64}", digest)):
        raise ProvisionError("Configure authorized artifact delivery on the server.")
    # HTTP logs may otherwise include the signed, temporarily usable asset URL.
    for name in {"httpx", "httpcore", *logging.Logger.manager.loggerDict.copy()}:
        if name in {"httpx", "httpcore"} or name.startswith(("httpx.", "httpcore.")):
            logging.getLogger(name).disabled = True

    headers = {"Accept": "application/octet-stream", "Authorization": f"Bearer {token}"}
    url = f"https://api.github.com/repos/{repo}/releases/assets/{asset_id}"
    try:
        with httpx.Client(timeout=30, follow_redirects=False, trust_env=False) as client:
            with client.stream("GET", url, headers=headers) as response:
                if response.status_code == 200:
                    write_bundle(response, path, digest)
                    return
                redirect = urlsplit(response.headers.get("Location", ""))
                if (response.status_code != 302 or redirect.scheme != "https"
                        or redirect.netloc not in ASSET_HOSTS):
                    raise ProvisionError("Artifact endpoint did not return an approved asset.")
            # Never forward the GitHub token to the signed asset URL.
            with client.stream("GET", redirect.geturl()) as response:
                if response.status_code != 200:
                    raise ProvisionError("Artifact download failed.")
                write_bundle(response, path, digest)
    except (httpx.HTTPError, OSError, ValueError):
        raise ProvisionError("Artifact download failed.") from None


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
        except (OSError, ValueError, BadZipFile, RuntimeError):
            raise ProvisionError("Could not verify and install the artifact bundle.") from None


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
