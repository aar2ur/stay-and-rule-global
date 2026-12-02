"""Validate the unexecuted notebook and its minimal source distribution."""

import ast
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import nbformat

from tools.create_nlp_colab_notebook import NOTEBOOK_PATH, build_notebook
from tools.prepare_nlp_colab import BUNDLE_FILES, ROOT, prepare_bundle


def test_notebook_structure_syntax_and_no_fabricated_outputs():
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nbformat.validate(notebook)
    assert json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8")) == build_notebook()
    for cell in notebook.cells:
        if cell.cell_type == "code":
            parsed = ast.parse(cell.source)
            assert cell.execution_count is None and cell.outputs == []
            # Worker snippets are Python strings executed by the isolated interpreter.
            for node in ast.walk(parsed):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "worker":
                    if node.args and isinstance(node.args[0], ast.Constant):
                        ast.parse(node.args[0].value)


def test_source_bundle_allowlist_manifest_and_reproducibility(tmp_path):
    first, second = tmp_path / "first.zip", tmp_path / "second.zip"
    prepare_bundle(first)
    prepare_bundle(second)
    assert first.read_bytes() == second.read_bytes()
    with ZipFile(first) as archive:
        assert set(archive.namelist()) == set(BUNDLE_FILES) | {"manifest.json"}
        manifest = json.loads(archive.read("manifest.json"))
        for name in BUNDLE_FILES:
            assert archive.read(name) == (ROOT / name).read_bytes()
            assert hashlib.sha256(archive.read(name)).hexdigest() == manifest[name]
        assert not any(name.endswith((".joblib", ".csv")) for name in archive.namelist())


def test_colab_pins_match_application_reference():
    def pins(path):
        return dict(line.split("==") for line in path.read_text().splitlines() if line and not line.startswith("#"))
    app = pins(ROOT / "requirements-app-lock.txt")
    colab = pins(ROOT / "requirements-nlp-colab.txt")
    assert set(colab) == {"numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "matplotlib"}
    assert all(app[name] == version for name, version in colab.items())
