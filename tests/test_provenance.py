"""`util.git_provenance` / `regression_provenance`: what an artefact records.

`git_dirty` exists to say "this cannot be reproduced from anything in git". It
counted untracked files too, so a scratch note sitting in the tree stamped every
artefact made beside it as unreproducible -- which trains the reader to ignore
the flag, and the flag is the whole point (shapefit/§164).

These run against a throwaway repo in tmp_path, so they assert the semantics
rather than whatever this checkout happens to look like.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import util


def _git(repo, *args):
    subprocess.run(("git", "-C", str(repo)) + args, check=True,
                   capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@t")
    _git(tmp_path, "config", "user.name", "t")
    (tmp_path / "tracked.py").write_text("x = 1\n")
    _git(tmp_path, "add", "tracked.py")
    _git(tmp_path, "commit", "-qm", "initial")
    return tmp_path


def test_clean_tree_is_not_dirty(repo):
    prov = util.git_provenance(str(repo))
    assert prov["git_dirty"] == "false"
    assert prov["git_untracked"] == "0"
    assert prov["git_commit"] != "unknown"


def test_untracked_file_is_counted_but_not_dirty(repo):
    (repo / "scratch_notes.md").write_text("notes\n")
    prov = util.git_provenance(str(repo))
    assert prov["git_dirty"] == "false", (
        "an untracked file changes nothing the checkout computes")
    assert prov["git_untracked"] == "1", (
        "but it must still be recorded -- an untracked MODULE can shadow")


def test_modified_tracked_file_is_dirty(repo):
    (repo / "tracked.py").write_text("x = 2\n")
    prov = util.git_provenance(str(repo))
    assert prov["git_dirty"] == "true"


def test_staged_but_uncommitted_is_dirty(repo):
    (repo / "tracked.py").write_text("x = 3\n")
    _git(repo, "add", "tracked.py")
    assert util.git_provenance(str(repo))["git_dirty"] == "true"


def test_never_raises_outside_a_repo(tmp_path):
    """A tarball checkout or a missing git must degrade, not fail the run."""
    prov = util.git_provenance(str(tmp_path))
    assert prov["git_commit"] == "unknown"
    assert prov["git_dirty"] in ("true", "false")


def test_regression_provenance_carries_the_cell_and_the_pins():
    prov = util.regression_provenance("covar: test cell")
    assert prov["cell"] == "covar: test cell"
    assert set(prov) >= {"cell", "created", "git_commit", "git_branch",
                         "git_dirty", "git_untracked", "desilike_sha",
                         "cosmoprimo_sha", "numpy_version", "scipy_version",
                         "python"}
    # The SHAs must be read from direct_url.json, never from the version string:
    # desilike and cosmoprimo both report 1.0.0 forever (AGENTS.md).
    for pkg in ("desilike", "cosmoprimo"):
        sha = prov[f"{pkg}_sha"]
        assert sha != "1.0.0"
        if sha not in ("unknown",) and not sha.startswith("version:"):
            assert len(sha) == 40 and all(c in "0123456789abcdef" for c in sha), (
                f"{pkg}_sha is not a git SHA: {sha!r}")
