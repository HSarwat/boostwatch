"""The example scripts must run end to end against the installed package."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_basic_usage_runs(tmp_path):
    script = tmp_path / "basic_usage.py"
    shutil.copy(EXAMPLES / "basic_usage.py", script)
    env = {"MPLBACKEND": "Agg", "PYTHONIOENCODING": "cp1252"}  # cp1252: a Windows console
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Done." in result.stdout
