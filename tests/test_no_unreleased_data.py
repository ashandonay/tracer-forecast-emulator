"""No DR2 survey data is tracked by git.

DR2's tables are computed from catalogs DESI has not released, and this repo is
public. `.gitignore` blocks any folder named dr2; `git add -f` would get past it.
"""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)


def test_no_dr2_folder_is_tracked():
    out = _git("ls-files")
    if out.returncode:
        pytest.skip("not a git checkout")
    assert [f for f in out.stdout.splitlines() if "dr2" in Path(f).parts[:-1]] == []


@pytest.mark.parametrize("path", [
    "src/tracer_forecast_emulator/data/dr2/desi_tracers.csv",
    "src/tracer_forecast_emulator/data/dr2/shot_noise/LRG1_shot_noise.csv",
    "src/tracer_forecast_emulator/data/dr2/survey_integrals/LRG1_survey_integrals.npz",
])
def test_dr2_folders_are_ignored(path):
    out = _git("check-ignore", "-q", path)
    if out.returncode == 128:
        pytest.skip("not a git checkout")
    assert out.returncode == 0
