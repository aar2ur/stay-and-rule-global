"""Build a minimal allowlisted source bundle without datasets or model binaries."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_FILES = (
    "nlp/sentiment.py",
    "nlp/train_sentiment.py",
    "reports/nlp_experiment.json",
    "reports/nlp_experiment.md",
    "reports/dataset_cards/tripadvisor_hotel_reviews.md",
    "requirements-nlp-colab.txt",
    "requirements-app-lock.txt",
)


def prepare_bundle(output: Path) -> dict:
    manifest = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in BUNDLE_FILES}
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        def write(name, payload):
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, payload)
        for name in BUNDLE_FILES:
            write(name, (ROOT / name).read_bytes())
        write("manifest.json", json.dumps(manifest, indent=2) + "\n")
    return {"path": str(output.resolve()), "bytes": output.stat().st_size,
            "sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "files": list(manifest)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "nlp_colab_source.zip")
    print(json.dumps(prepare_bundle(parser.parse_args().output), indent=2))
