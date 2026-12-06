"""Build a local, allowlisted source snapshot or checksum-verified asset ZIP."""
import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_STORED, ZipFile

from deploy.provision import ROOT, SENTIMENT, artifact_manifest, checked_path, verify_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("source", "assets"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-sentiment", action="store_true",
                        help="Include the original sentiment binary only after its hosting basis is documented.")
    args = parser.parse_args()
    if args.include_sentiment and args.kind != "assets":
        parser.error("--include-sentiment applies only to an asset ZIP")
    output = args.output.resolve()
    if args.kind == "source":
        output.mkdir()
        for name in Path(__file__).with_name("release_files.txt").read_text(encoding="utf-8").splitlines():
            target = checked_path(output, name)
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(checked_path(ROOT, name), target)
    else:
        manifest = artifact_manifest()
        if not args.include_sentiment:
            del manifest[SENTIMENT]
        verify_files(ROOT, manifest)
        with ZipFile(output, "x", compression=ZIP_STORED) as archive:
            for name in manifest:
                archive.write(ROOT / name, name)
        with output.open("rb") as stream:
            print(f"Asset ZIP SHA-256: {file_digest(stream, 'sha256').hexdigest()}")


if __name__ == "__main__":
    main()
