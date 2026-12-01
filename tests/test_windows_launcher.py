import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(os.name != "nt", reason="Windows launcher")
def test_windows_launcher_accepts_successful_imports_that_emit_warnings():
    venv = Path(sys.prefix)
    stamp = venv / "camheartbeat-requirements.sha256"
    requirements = ROOT / "Data_collection/requirements-platform.txt"
    expected = hashlib.sha256(requirements.read_bytes()).hexdigest().upper()
    if not stamp.exists() or stamp.read_text(encoding="ascii").strip() != expected:
        pytest.skip("requires an environment installed by the Windows platform installer")
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
         str(ROOT / "Data_collection/start_platform_windows.ps1"), "-VenvPath", str(venv),
         "-Port", "0", "-NoBrowser"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=90,
    )
    assert result.returncode != 0
    assert "Port must be between 1 and 65535" in result.stdout + result.stderr
