"""The example scripts must run end to end against this checkout."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = REPO_ROOT / "examples"


def test_basic_usage_runs(tmp_path):
    script = tmp_path / "basic_usage.py"
    shutil.copy(EXAMPLES / "basic_usage.py", script)
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "cp1252"}  # cp1252: a Windows console
    # The subprocess doesn't inherit sys.path; put the checkout first so the
    # example imports this boostwatch even when the package isn't installed.
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(REPO_ROOT), os.environ.get("PYTHONPATH")) if p
    )
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "Done." in result.stdout
