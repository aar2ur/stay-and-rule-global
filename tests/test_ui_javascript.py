import shutil
import subprocess
from pathlib import Path

import pytest


def test_javascript_error_recovery_and_request_lifecycle():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed for the dependency-free JavaScript lifecycle test")
    result = subprocess.run(
        [node, str(Path(__file__).with_name("ui_request_lifecycle.mjs"))],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr
