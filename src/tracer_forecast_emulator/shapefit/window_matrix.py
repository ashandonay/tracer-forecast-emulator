"""Survey window matrices for the forecasts, one tree shared by both analyses.

The Fisher is ``F = D^T C^-1 D`` and needs ``D`` and ``C`` to describe the SAME
observable. thecov gives us ``C`` for the window-CONVOLVED multipoles; with
the unconvolved ``dP_theory/dtheta`` as derivatives the two describe different
quantities, sigma(qiso) and sigma(qap) come out 25-32% too tight, and the
whole-forecast error is 30.6% against DESI, versus 16.9% once the derivatives
are convolved.

This module supplies the missing ``W``. It is built from the SAME randoms and
the SAME FKP weights that `thecov_kernels._load_randoms` feeds the covariance,
so the two sides match by construction rather than by assumption -- which is the
entire point, and the reason not to substitute DESI's shipped window here.

Randoms-derived survey geometry, i.e. inside the no-fudge-factors carve-out: the
selection function is an input, the results are not.

VALIDATED against DESI's own window, not merely self-consistent. Using
the rotation invariance of `F = D^T C^-1 D`, two self-consistent
configurations built on DESI's covariance -- ours+unrotated vs DESI's
rotated+rotated -- agree to 2.1-2.2% on the compressed sigmas for LRG2 and ELG2.
Anything that changes this file should re-run that check
(scratch: winval.py pattern).

Build (~90 s/tracer, one-off, cached beside the kernels):

    python window_matrix.py --tracers LRG2
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Hankel grid for pypower's transforms. Must be log-spaced.
_KHANKEL = np.geomspace(1e-4, 1e1, 2048)
_KIN_LIM = (1e-4, 0.5)
# Boxes stitched to cover the dynamic range. The smallest is grown per tracer to
# contain the survey (ELG2 and QSO reach ~7400 Mpc/h and fail a fixed 5000).
_BOXES = (60000.0, 20000.0, 5000.0)
_NMESH = 256


def window_path(tracer_bin: str, data_release: str = "dr1") -> Path:
    """DR1's windows sit at the top of the folder, any other release's in its own."""
    from tracer_forecast_emulator.util import thecov_kernels_dir
    d = thecov_kernels_dir("shapefit").parent / "window_matrices"
    return (d if data_release == "dr1" else d / data_release) / f"win_{tracer_bin}.npy"


def build_window(tracer_bin: str, out: Path | None = None) -> Path:
    """DR1 smooth window from the randoms, stitched over three box sizes.

    Another release's is built where its catalogues are, by the same steps
    (`survey/nersc_make_survey_integrals.py`).
    """
    import re
    from tracer_forecast_emulator.bao.thecov_kernels import _load_randoms
    from tracer_forecast_emulator.bao.windowed_cov import _LSS_DIR
    from tracer_forecast_emulator.shapefit.compare_to_desi import _DESI_SAMPLE
    from tracer_forecast_emulator.bao.windowed_cov import _BAO_SAMPLE
    # The two analyses do not share 0.8<z<1.1: shapefit fits LRG3 (LRG only),
    # BAO fits the combined LRG3_ELG1 (LRG+ELG_LOPnotqso). DESI split them
    # deliberately -- ELG1 failed the pre-unblinding fibre-collision tests for
    # growth-rate measurements while staying harmless for BAO (DESI 2024 V
    # Sec 2) -- so this map has a bin BAO must not use and lacks the one it
    # needs. shapefit's entries win where both define a key; the BAO-only bins
    # fill in. The window itself is analysis-independent (built on a fixed
    # Hankel grid from the randoms alone, with no fit-range dependence), which
    # is why one shared tree of window matrices is correct here where the
    # kernels needed per-analysis scoping.
    _DESI_SAMPLE = {**_BAO_SAMPLE, **_DESI_SAMPLE}
    from tracer_forecast_emulator.bao import fkp_analytic_cov as fac
    from pypower import CatalogSmoothWindow, PowerSpectrumSmoothWindow

    m = re.match(r"(.+)_GCcomb_z([\d.]+)-([\d.]+)$", _DESI_SAMPLE[tracer_bin])
    cat, _ = _load_randoms(str(_LSS_DIR), m.group(1), float(m.group(2)),
                           float(m.group(3)), fac.fkp_p0_for(tracer_bin),
                           1.0, alpha_from_data=False)
    pos = np.asarray(cat["POSITION"])
    # The SAME weight thecov's kernels use. Do not "improve" this independently.
    w = np.asarray(cat["WEIGHT"]) * np.asarray(cat["WEIGHT_FKP"])

    extent = float((pos.max(axis=0) - pos.min(axis=0)).max())
    boxes = list(_BOXES[:-1]) + [max(_BOXES[-1], 1.25 * extent)]
    wins = []
    for boxsize in boxes:
        wins.append(CatalogSmoothWindow(
            randoms_positions1=pos, randoms_weights1=w,
            edges={"step": 2 * np.pi / boxsize}, projs=(0, 2, 4, 6, 8),
            los="firstpoint", boxsize=boxsize, nmesh=_NMESH,
            position_type="pos", dtype="f8").poles)
    win = PowerSpectrumSmoothWindow.concatenate_x(*wins, frac_nyq=0.9)
    out = Path(out) if out is not None else window_path(tracer_bin)
    out.parent.mkdir(parents=True, exist_ok=True)
    win.save(str(out))
    return out


def load_wmatrix(tracer_bin: str, kout, projsin=(0, 2, 4), projsout=(0, 2),
                 data_release: str = "dr1"):
    """Normalised window matrix on our fit grid, ready for `wmatrix=`.

    Two traps, both silent if you miss them:

    1. **pypower 1.0.0 bug.** With `k` given and `sep=None`,
       `smooth_window.py:1199` does `self.sep = xy / self.kin[::-1]` but never
       assigns `self.kin` (it means `self.k`). Pass BOTH, satisfying its own
       `k * sep[::-1] = const` check with `xy = 1`.

    2. **Normalisation.** pypower's matrix carries the window's `wnorm`, and
       passing a bare `kout` array leaves `wnorm_ref = 1`, so the result is off
       by a large scalar (70321 for LRG2). desilike does NOT raise on this: the
       theory comes back ~1e9 instead of ~1e4 and every sigma prints as 0.00000.
       The l0->l0 column sums are constant to 5 s.f., confirming it is purely a
       normalisation, so rescale by their mean -- a flat unit P0 then convolves
       to 1.
    """
    from pypower import PowerSpectrumSmoothWindow, PowerSpectrumSmoothWindowMatrix
    path = window_path(tracer_bin, data_release)
    if not path.exists():
        how = (f"`python window_matrix.py --tracers {tracer_bin}` (~90 s)"
               if data_release == "dr1" else "survey/nersc_make_survey_integrals.py")
        raise FileNotFoundError(
            f"no {data_release} window matrix for {tracer_bin}: {path}. Build it with {how}.")
    win = PowerSpectrumSmoothWindow.load(str(path))
    wm = PowerSpectrumSmoothWindowMatrix(
        np.asarray(kout), projsin=projsin, projsout=projsout, window=win,
        k=_KHANKEL, sep=1.0 / _KHANKEL[::-1], kin_lim=_KIN_LIM)
    V = np.asarray(wm.value)
    nin, nout = V.shape[0] // len(projsin), V.shape[1] // len(projsout)
    wm.value[...] = V / V[:nin, :nout].sum(axis=0).mean()
    wm.data_release = data_release     # `check_window_release` reads it
    return wm


def check_window_release(wmatrix, data_release: str) -> None:
    """Refuse a window of one release beside a covariance of another.

    Nothing else would notice: the grids agree and the errors come out plausible. DESI's
    own bundle windows carry no release and pass.
    """
    have = getattr(wmatrix, "data_release", data_release)
    if have != data_release:
        raise ValueError(f"wmatrix is {have}'s window, but the forecast is for {data_release}")


# Cached per PROCESS. The matrix depends only on (tracer, fit grid) -- nothing
# about the design point -- but `load_wmatrix` re-reads a window off disk and
# rebuilds the Hankel matrix on every call, which a generator worker would
# otherwise pay for on every sample. Mirrors `windowed_cov._WM_CACHE` on the
# BAO side, which exists for the same reason.
_WM_CACHE: dict = {}


def fit_wmatrix(tracer_bin: str, fit_kmin: float = 0.02, kmax: float = 0.2,
                dk: float = 0.005, projsout=(0, 2), data_release: str = "dr1"):
    """The window matrix on the ShapeFit fit grid, ready for `wmatrix=`.

    `load_wmatrix` takes the output k grid, and `build_shapefit_likelihood`
    takes a wmatrix -- so something has to know the fit grid BEFORE the
    likelihood that defines it exists. Callers used to resolve that by building
    a throwaway likelihood just to read `observable.k[0]` off it; the grid is
    fixed by (fit_kmin, kmax, dk) = `core._KLIM`, so it can be written down
    instead, which is what makes the per-process cache possible.

    The grid must match `observable.k` bin for bin. It is not checked here --
    `build_shapefit_likelihood` holds both sides and checks it there.

    NB `fit_kmin` is `core`'s `kmin_eff`, i.e. `max(klim_spec[0], 2pi/V^(1/3))`,
    not `klim_spec[0]`. At DESI volumes the guard never binds (2pi/L is ~0.006
    against the 0.02 fit kmin, and stays there over the whole Omega_m prior),
    so the default is the fit kmin -- but that is an empirical fact about this
    survey, not an identity, and the grid check downstream is what enforces it.
    """
    key = (str(tracer_bin), float(fit_kmin), float(kmax), float(dk),
           tuple(int(p) for p in projsout), str(data_release))
    hit = _WM_CACHE.get(key)
    if hit is not None:
        return hit
    kout = np.arange(fit_kmin + dk / 2.0, kmax, dk)
    wm = load_wmatrix(tracer_bin, kout, projsin=(0, 2, 4),
                      projsout=tuple(int(p) for p in projsout), data_release=data_release)
    _WM_CACHE[key] = wm
    return wm


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tracers", nargs="+", required=True)
    for t in ap.parse_args().tracers:
        print(f"{t}: wrote {build_window(t)}")
