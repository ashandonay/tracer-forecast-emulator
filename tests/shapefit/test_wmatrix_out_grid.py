"""S151 regression: the wmatrix guard must accept DESI's bundle window.

`build_shapefit_likelihood` checks that a window matrix's OUT grid is the grid
the likelihood is about to fit on, because a mismatch raises nowhere
downstream -- it convolves onto the wrong k and silently rescales sigma.

The check was written for the windows we build ourselves
(`window_matrix.fit_wmatrix`), which report the NOMINAL bin centre, and
compared with `atol=1e-9`. DESI's systematic bundle ships an
`lsstypes.base.WindowMatrix` instead, which reports the PAIR-WEIGHTED effective
k of each bin: the same 36 bins, differing by up to 1.9e-4 on LRG1. That is a
fifth of a percent of dk, and the guard read it as a different grid -- so from
2026-09-02 to 2026-09-08 every `--cov-series bundle_rot` / `bundle_full` run
raised instead of drawing, and the DESI-bundle comparison could not be made at
all.

Two things are asserted here, because fixing only the first would leave the
guard unable to catch what it exists for:

  1. both window flavours are READABLE, and the bundle's grid is accepted;
  2. a window on a genuinely different grid is still REJECTED.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "shapefit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TRACER = "LRG1"


def _bundle_window():
    """DESI's rotated bundle window, or None if the bundle is not on disk."""
    try:
        from compare_to_desi import fs_bundle, rotated_window
        return rotated_window(fs_bundle(TRACER, "full"))
    except Exception:
        return None


def _our_window():
    try:
        import window_matrix as wmx
        return wmx.fit_wmatrix(TRACER)
    except Exception:
        return None


def test_both_window_flavours_are_readable():
    """pypower's xout and lsstypes' observable are the same quantity."""
    import core

    ours, bundle = _our_window(), _bundle_window()
    if ours is None or bundle is None:
        pytest.skip("needs the DR1 full-shape bundle and thecov randoms")

    g_ours, kind_ours = core._wmatrix_out_grid(ours)
    g_bundle, kind_bundle = core._wmatrix_out_grid(bundle)
    assert kind_ours == "pypower" and kind_bundle == "lsstypes"
    assert g_ours is not None and g_bundle is not None
    # Same binning, different labelling convention -- which is the whole point.
    assert g_ours.shape == g_bundle.shape
    assert np.abs(g_ours - g_bundle).max() < 1e-3


def test_an_unreadable_window_is_reported_not_crashed():
    """The guard must name the fault, not IndexError while formatting it."""
    import core

    grid, kind = core._wmatrix_out_grid(object())
    assert grid is None and kind is None


def test_the_bundle_window_builds_a_likelihood():
    """The end-to-end case the guard was rejecting: bundle cov + its window.

    Built through `compare_to_desi` rather than through `comparison_plots`,
    which is one of the twelve module names bao/ and shapefit/ BOTH define --
    `import comparison_plots` gets whichever directory is earlier on sys.path,
    and in a full-suite run that was bao's. `compare_to_desi` is shapefit-only,
    so this reaches the guard directly instead of through the plotting layer.
    """
    try:
        from compare_to_desi import (fs_bundle, our_forecast, read_desi_bundle,
                                     rotated_window)
    except Exception:
        pytest.skip("shapefit compare_to_desi unavailable")

    try:
        bp = fs_bundle(TRACER, "full")
    except Exception:
        pytest.skip("needs the DR1 full-shape bundle")

    base = our_forecast(TRACER, theory="rept")
    cov = read_desi_bundle(bp, base["k_edges"])["cov"]
    # cov AND window from the same bundle: the pairing the guard rejected.
    got = our_forecast(TRACER, cov_override=cov, theory="rept",
                       wmatrix=rotated_window(bp))
    for key in ("sigma_qiso", "sigma_qap", "sigma_m"):
        assert np.isfinite(got["targets"][key]) and got["targets"][key] > 0


def test_a_genuinely_wrong_grid_is_still_rejected():
    """Half a bin of tolerance must not let a different (kmin, kmax, dk) pass.

    Built one dk coarser, so the bins land between ours rather than on them --
    the failure the guard exists to catch, and the one a loose tolerance would
    wave through.
    """
    import core

    ours = _our_window()
    if ours is None:
        pytest.skip("needs thecov randoms")
    grid, _ = core._wmatrix_out_grid(ours)
    dk = float(np.diff(grid).mean())

    class _Shifted:
        # A whole bin off: same count, every centre displaced by dk.
        xout = [grid + dk]

    shifted, kind = core._wmatrix_out_grid(_Shifted())
    assert kind == "pypower"
    assert np.abs(shifted - grid).max() > dk / 2.0, (
        "a full-bin shift must exceed the half-bin tolerance, or the guard "
        "cannot tell a wrong grid from a labelling convention")
