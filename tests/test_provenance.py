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
from pathlib import Path

import numpy as np
import pytest


from tracer_forecast_emulator import util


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
    prov = util.regression_provenance("covar: test build")
    assert prov["description"] == "covar: test build"
    assert set(prov) >= {"description", "created", "git_commit", "git_branch",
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


# ---------------------------------------------------------------------------
# build_args (shapefit/§164): what the builder saw, not a description of it.
# ---------------------------------------------------------------------------
def _builder(N_tracers, theta, windowed_cov=False, klim=(0.02, 0.2), wmatrix=None):
    return None


def test_resolved_call_records_the_defaults_the_caller_never_wrote():
    got = util.resolved_call(_builder, {"N_tracers": 1e6, "theta": {}},
                             exclude=("N_tracers", "theta"))
    assert got == {"windowed_cov": "False", "klim": "(0.02, 0.2)",
                   "wmatrix": "None"}, (
        "an inherited default is exactly how the harness pinned the wrong cell")


def test_resolved_call_binds_against_the_real_shapefit_builder():
    """Against the real signature, without calling it: a default added or
    changed in `build_shapefit_likelihood` must show up here."""
    pytest.importorskip("desilike")
    from tracer_forecast_emulator.shapefit import core as sf_core
    got = util.resolved_call(sf_core.build_shapefit_likelihood,
                             {"N_tracers": 1e6, "theta_cosmo": {}, "tracer_bin": "LRG2",
                              "windowed_cov": True},
                             exclude=("N_tracers", "theta_cosmo"))
    assert got["windowed_cov"] == "True"
    assert got["theory_cls"].endswith("REPTVelocileptorsTracerPowerSpectrumMultipoles")
    assert "N_tracers" not in got and "theta_cosmo" not in got


def test_describe_value_hashes_window_matrices_by_content():
    class _Window:                     # pypower/lsstypes expose the matrix as .value
        def __init__(self, a):
            self.value = a
    w1, w2 = np.eye(3), np.eye(3)
    w3 = np.eye(3); w3[0, 1] = 1e-12
    assert util.describe_value(_Window(w1)) == util.describe_value(_Window(w2))
    assert util.describe_value(_Window(w1)) != util.describe_value(_Window(w3)), (
        "a changed window must be caught even when its grid is not")
    assert "array(3, 3)" in util.describe_value(_Window(w1))


def _dump(path, args):
    np.savez(path, **{f"provenance/build_args/LRG2/covar/{k}": np.array(v)
                      for k, v in args.items()},
             **{"provenance/description": np.array("prose"), "x": np.zeros(2)})


def test_compare_fails_when_the_build_args_differ(tmp_path, capsys):
    """`util.report_provenance` -- shared by both harnesses' compare."""
    _dump(tmp_path / "a.npz", {"windowed_cov": "True", "klim_spec": "(0.02, 0.2, 0.005)"})
    _dump(tmp_path / "b.npz", {"windowed_cov": "True", "klim_spec": "(0.02, 0.2, 0.005)"})
    _dump(tmp_path / "c.npz", {"windowed_cov": "False", "klim_spec": "(0.02, 0.2, 0.005)"})
    a, b, c = (np.load(tmp_path / f"{n}.npz") for n in "abc")
    assert util.report_provenance(a, b) is True
    assert util.report_provenance(a, c) is False
    assert "windowed_cov" in capsys.readouterr().out


def test_compare_refuses_a_dump_without_build_args(tmp_path):
    _dump(tmp_path / "new.npz", {"windowed_cov": "True"})
    np.savez(tmp_path / "old.npz", **{"provenance/cell": np.array("prose"), "x": np.zeros(2)})  # a pre-build_args dump
    new, old = np.load(tmp_path / "new.npz"), np.load(tmp_path / "old.npz")
    assert util.report_provenance(old, new) is False


def test_record_build_args_refuses_a_configuration_that_varies_across_rows():
    out = {}
    util.record_build_args(out, "LRG2", "covar", [{"k": "1"}, {"k": "1"}])
    assert out == {"provenance/build_args/LRG2/covar/k": np.array("1")}
    with pytest.raises(RuntimeError, match="vary across the grid"):
        util.record_build_args({}, "LRG2", "covar", [{"k": "1"}, {"k": "2"}])


@pytest.mark.parametrize("tree", ["bao", "shapefit"])
def test_both_harnesses_use_the_shared_machinery(tree):
    """No private copy of compare, dump-writing or provenance left to drift."""
    pytest.importorskip("desilike")
    import importlib
    from tracer_forecast_emulator import regress
    rs = importlib.import_module(f"tracer_forecast_emulator.{tree}.regress_sigmas")
    assert rs.cli is regress.cli
    assert rs.record is regress.record
    assert rs.write_dump is regress.write_dump
    for private in ("cmd_compare", "_record", "_report_provenance", "_THREAD_VARS"):
        assert not hasattr(rs, private), private
    assert regress.report_provenance is util.report_provenance
    assert regress.resolve_regress_dump is util.resolve_regress_dump


def _baseline(path, created, branch="main", dirty="false", commit="abc1234def"):
    np.savez(path, **{"provenance/created": np.array(created),
                      "provenance/git_branch": np.array(branch),
                      "provenance/git_dirty": np.array(dirty),
                      "provenance/git_commit": np.array(commit),
                      "x": np.zeros(2)})


def test_compare_baseline_is_the_newest_clean_main_dump(tmp_path, capsys):
    """`compare baseline`: nothing else records which dump is current."""
    _baseline(tmp_path / "baseline_main_old.npz", "2026-09-20T10:00:00")
    _baseline(tmp_path / "baseline_main_new.npz", "2026-09-23T10:00:00")
    _baseline(tmp_path / "baseline_pr.npz", "2026-09-24T10:00:00", branch="some-pr")
    _baseline(tmp_path / "baseline_dirty.npz", "2026-09-25T10:00:00", dirty="true")
    np.savez(tmp_path / "baseline_ancient.npz", x=np.zeros(2))          # no provenance
    _baseline(tmp_path / "retired_main.npz", "2026-09-26T10:00:00")     # not baseline_*
    got = util.resolve_regress_dump("baseline", tmp_path)
    assert Path(got).name == "baseline_main_new.npz"
    assert "baseline_main_new.npz" in capsys.readouterr().out      # says which
    assert util.resolve_regress_dump("some/dump.npz", tmp_path) == "some/dump.npz"


def test_compare_baseline_refuses_when_none_qualifies(tmp_path):
    _baseline(tmp_path / "baseline_pr.npz", "2026-09-24T10:00:00", branch="some-pr")
    with pytest.raises(SystemExit, match="baseline_pr.npz"):
        util.resolve_regress_dump("baseline", tmp_path)
