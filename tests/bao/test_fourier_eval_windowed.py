"""Regression: the bao 'fourier' eval quantity must score against the WINDOWED
ground truth the training labels were generated with.

`generate_covar_data.py --space fourier --windowed` writes its labels to the
`fourier/` quantity segment, because the generator passes --space straight to
`get_default_save_path`. Eval resolves its ground-truth generator through
`util.get_pipeline`, which knew only 'config' and 'covar' -- and 'covar' calls
`fourier_space.run_fisher()` with no window arguments, where `windowed_cov`
then defaulted to False (it defaults to the production cell since bao/§129). So a model trained on windowed labels was scored against an
unwindowed truth: on LRG2 that is a ~18-22% error which is pure convention
mismatch, invisible because nothing raises.

This is the SECOND time the same defaults-off trap has landed. The generator
emitted unwindowed labels for exactly the same reason (S106,
`fourier_space._worker_run_fisher_sigma`); that side was fixed and this side was
not, so it is worth a test rather than a comment.

Two things are asserted, because the first alone would not catch a windowed
call that windows the WRONG thing:

  1. 'fourier' passes windowing through to run_fisher and 'covar' does not
     (wiring only -- no cosmology, runs anywhere);
  2. 'fourier' reproduces REAL stored labels while 'covar' does not
     (semantics -- needs the kernels and the v2 training set).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
# Repo root only, for `import util`. Deliberately NOT bao/ or shapefit/: those
# trees hold eleven same-named modules, and putting either on sys.path binds
# them under bare keys that shadow the other's for the rest of the session.
# Everything else here goes through tracer_forecast_emulator.<tree>.<module>.
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

TRACER = "LRG2"          # anisotropic: qparqper, 3 targets
ISO_TRACER = "QSO"       # isotropic: qiso, monopole-only, 1 target
# Stated, not imported from the code under test: an isotropic bin fits the
# monopole alone, so projsout must follow the FIT. Hard-coding it keeps the
# oracle independent of `core.is_iso_tracer_bin` (and avoids importing a `core`
# that resolves to shapefit's module in a full-suite run).
EXPECTED_APMODE = {"LRG2": "qparqper", "QSO": "qiso"}
# The grid the cached BAO kernels are built on (kmin0.01_kmax0.3) and the
# generator's --kmax-cov default. A mismatch here does not raise; it convolves
# onto the wrong k and rescales sigma, so the value is pinned deliberately.
EXPECTED_KMAX_COV = 0.30

# The cosmo params a `base` run does NOT vary. eval.py never supplies these --
# it samples only `param_names` -- so any test that adds them by hand is testing
# a call shape eval.py cannot make. That is exactly how the KeyError('Ok') below
# survived: the smoke test hit it, worked around it here, and the workaround
# then hid it from the regression test too.
_FIXED_COSMO = {"Ok": 0.0, "w0": -1.0, "wa": 0.0}
_SAMPLE = {"N_tracers": 6.0e5, "Om": 0.31, "hrdrag": 101.0, **_FIXED_COSMO}


def _v2_dir():
    """The windowed Fourier v2 training set, or None if it is not on this box.

    Resolves the root through `util._scratch_root` rather than reading
    os.environ["SCRATCH"] directly. An unset SCRATCH is the local convention
    (the helper falls back to ~/scratch, which is where the data actually
    lives), not a missing dependency -- reading the env var made a fully
    provisioned box skip this test, the only one that checks the windowed eval
    path against REAL stored labels, while reporting a cause that was not true.
    """
    try:
        import util
        scratch = util._scratch_root()
    except Exception:                                          # pragma: no cover
        scratch = os.environ.get("SCRATCH")
    if not scratch:
        return None
    p = Path(scratch) / ("bedcosmo/num_tracers/emulator/bao/training_data/"
                         "dr1/base/fourier/v2")
    return p if (p / f"{TRACER}_test.npz").exists() else None


def test_unknown_quantity_still_rejected():
    """The guard must keep rejecting typos rather than defaulting to something."""
    import util
    with pytest.raises(ValueError, match="Unknown quantity for bao"):
        util.get_pipeline("bao", "windowed", tracer_bin=TRACER)


@pytest.mark.parametrize("tracer", [TRACER, ISO_TRACER])
def test_fourier_wires_windowing_through_and_covar_does_not(monkeypatch, tracer):
    """Wiring only: what reaches run_fisher, without computing a forecast.

    Both apmodes are exercised. An isotropic bin fits the monopole ALONE, so a
    qiso tracer handed projsout=(0, 2) builds a window whose second half has no
    data vector to land on -- and BGS/QSO are two of the six tracers this
    emulator serves, so the branch is not hypothetical.
    """
    import util
    # Imported by PACKAGE path, which is what util.get_pipeline now uses -- the
    # bare-name modules are DIFFERENT sys.modules objects, so patching those
    # would patch something the code under test never looks at. No sys.path
    # manipulation is needed at all any more.
    from tracer_forecast_emulator.bao import fourier_space
    from tracer_forecast_emulator.bao import windowed_cov

    seen = {}

    class _Captured(Exception):
        """Stop at the run_fisher boundary -- the kwargs are the whole point."""

    def _fake_run_fisher(sample, **kw):
        seen.clear(); seen.update(kw)
        # Raise rather than return a stand-in: run_fisher returns raw Fisher
        # covariance elements whose schema this test would otherwise be coupled
        # to, and which would silently rot as those internals move.
        raise _Captured

    monkeypatch.setattr(fourier_space, "run_fisher", _fake_run_fisher)
    # The real wmatrix needs the cached kernels; the identity of the object is
    # what matters here, not its contents.
    sentinel = object()
    wm_calls = []

    def _fake_wmatrix(*a, **k):
        wm_calls.append((a, k))
        return sentinel

    monkeypatch.setattr(windowed_cov, "bao_fit_wmatrix", _fake_wmatrix,
                        raising=False)

    expected_apmode = EXPECTED_APMODE[tracer]

    for quantity, expect_window in (("fourier", True), ("fourier_fidcoords", True),
                                    ("covar", False)):
        wm_calls.clear()          # per-quantity, else 'fourier' leaks into 'covar'
        _, _, ground_truth_fn, _ = util.get_pipeline(
            "bao", quantity, tracer_bin=tracer,
            param_names=["N_tracers", "Om", "hrdrag"])
        with pytest.raises(_Captured):
            ground_truth_fn(None, dict(_SAMPLE))

        if expect_window:
            assert seen.get("windowed_cov") is True, (
                "'fourier' must ask run_fisher for the windowed covariance; "
                "run_fisher defaults it OFF")
            assert seen.get("wmatrix") is sentinel, (
                "'fourier' must pass a wmatrix -- windowed_cov=True without one "
                "does not window on the BAO fit grid")
            assert seen.get("kmax_cov") == pytest.approx(EXPECTED_KMAX_COV), (
                f"kmax_cov must match the cached kernels' grid "
                f"({EXPECTED_KMAX_COV}); a mismatch silently rescales sigma")
            assert wm_calls, "'fourier' must build a wmatrix"
            _, wm_kw = wm_calls[-1]
            assert wm_kw.get("apmode") == expected_apmode, (
                f"{tracer} is {expected_apmode}; projsout follows the FIT, so "
                f"the wrong apmode builds a window whose output half has no "
                f"data vector to land on")
            assert wm_kw.get("kmax") == pytest.approx(EXPECTED_KMAX_COV)
            # Stated, not read from core.FOURIER_QUANTITY: the directory names
            # are on disk and in bedcosmo's emulators.yaml.
            expect_coords = {"fourier": "theta", "fourier_fidcoords": "fiducial"}
            assert seen.get("coords") == expect_coords[quantity], (
                f"'{quantity}' must score in {expect_coords[quantity]} coordinates")
        else:
            assert not wm_calls, "'covar' must not build a window at all"
            # `is False`, not falsy: run_fisher now DEFAULTS to the windowed
            # cell (bao/§129), so a 'covar' that omitted the argument would pass
            # a falsy check while computing the windowed forecast.
            assert seen.get("windowed_cov") is False, (
                "'covar' is the UNWINDOWED forecast and must ask for it by name; "
                "changing it would move every existing covar result")
            assert seen.get("wmatrix") is None


@pytest.mark.slow
def test_fourier_reproduces_the_stored_windowed_labels():
    """Semantics: the eval ground truth IS the generator's own computation."""
    data_dir = _v2_dir()
    if data_dir is None:
        pytest.skip("needs the windowed fourier/v2 training set "
                    "(bao/training_data/dr1/base/fourier/v2)")
    try:
        import util
    except Exception as exc:                                   # pragma: no cover
        pytest.skip(f"util unavailable: {exc}")

    d = np.load(data_dir / f"{TRACER}_test.npz", allow_pickle=True)
    x, y = d["x"], d["y"]
    param_names, target_names = list(d["param_names"]), list(d["target_names"])

    # One typical row plus the most extreme row in the split: the extreme row is
    # where a windowing mismatch is largest, so it is the one worth pinning.
    yn = (y - y.mean(0)) / y.std(0)
    rows = [0, int(np.argmax((yn ** 2).sum(1)))]

    try:
        _, names, gt_windowed, _ = util.get_pipeline(
            "bao", "fourier", tracer_bin=TRACER, param_names=param_names)
        _, _, gt_unwindowed, _ = util.get_pipeline(
            "bao", "covar", tracer_bin=TRACER, param_names=param_names)
    except ValueError as exc:
        # Distinguish "environment lacks the kernels" (skip) from "'fourier' is
        # not a recognised quantity" (the regression itself -- must FAIL, or
        # this test silently passes as a skip on exactly the broken code).
        if "Unknown quantity for bao" in str(exc):
            pytest.fail(f"'fourier' is not a recognised bao eval quantity: {exc}")
        pytest.skip(f"needs the cached thecov BAO kernels: {exc}")
    except Exception as exc:
        pytest.skip(f"needs the cached thecov BAO kernels: {exc}")

    worst_windowed, worst_unwindowed = 0.0, 0.0
    for i in rows:
        sample = {**dict(zip(param_names, x[i].astype(float))), **_FIXED_COSMO}
        got = gt_windowed(None, dict(sample))
        alt = gt_unwindowed(None, dict(sample))
        for c, name in enumerate(target_names):
            label = float(y[i, c])
            worst_windowed = max(worst_windowed, abs(got[name] / label - 1.0))
            worst_unwindowed = max(worst_unwindowed, abs(alt[name] / label - 1.0))

    # Same computation as the generator, so this is solver reproducibility, not
    # an accuracy budget -- it was measured at 0.000%.
    assert worst_windowed < 1e-3, (
        f"'fourier' must reproduce the stored windowed labels; worst relative "
        f"deviation {worst_windowed:.3%}. The eval ground truth has drifted "
        f"from generate_covar_data.py --space fourier --windowed.")
    # Guards the test itself: if windowing stopped mattering, assertion 1 could
    # pass while scoring against the wrong observable.
    assert worst_unwindowed > 0.05, (
        f"'covar' should differ substantially from windowed labels (got "
        f"{worst_unwindowed:.3%}); if these now agree, this test proves nothing.")


@pytest.mark.parametrize("quantity", ["fourier", "covar"])
def test_ground_truth_works_with_only_the_varied_params(quantity):
    """Call get_pipeline the way eval.py ACTUALLY does: varied params only.

    eval.py builds samples from `default_priors`, which get_pipeline restricts to
    `param_names` -- so a `base` run passes N_tracers/Om/hrdrag and nothing else.
    `run_fisher` then needs Ok/w0/wa, which the GENERATOR supplies via
    param_defaults but this path did not, so `_to_bao_cosmo_params` raised
    KeyError('Ok') on every single sample.

    That failure was invisible: eval.py's collection loop catches every
    exception and redraws, so `while len(true_rows) < n_samples` never
    terminated. It burned 100% CPU for hours, printed nothing, and produced no
    plots -- and was mistaken for the ground truth simply being expensive.
    Both bao Fourier quantities are covered; `covar` had the bug first.
    """
    try:
        import util
        from util import latin_hypercube_samples
    except Exception as exc:                                   # pragma: no cover
        pytest.skip(f"util unavailable: {exc}")
    try:
        priors, _, gt, setup = util.get_pipeline(
            "bao", quantity, tracer_bin=TRACER,
            param_names=["N_tracers", "Om", "hrdrag"])
    except Exception as exc:
        pytest.skip(f"needs the cached thecov BAO kernels: {exc}")

    assert not (set(priors) & set(_FIXED_COSMO)), (
        "priors should hold only the varied params, which is precisely why the "
        "fixed ones must reach run_fisher some other way")

    sample = {k: float(v) for k, v in
              latin_hypercube_samples(priors, n_samples=2, seed=42)[0].items()}
    out = gt(setup, dict(sample))          # NO _FIXED_COSMO -- that is the point
    assert set(out) and all(np.isfinite(list(out.values()))), out
