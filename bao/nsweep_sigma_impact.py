"""What the N-dependence of the window kernels costs in the FINAL sigmas.

§107's sweep measured `ours/thecov` at fixed k and found it nearly constant in
N (3.50 at N=0.35 to 3.85 at N=1.5, ~9%). Turning that into a statement about
the forecast needed a propagation, and two different rules of thumb disagreed:
sigma ~ sqrt(C) gives -3.5%, while §94's measured response (our covariance is
3.86x DESI's on the diagonal yet the sigma swap ratio was 1.43, i.e.
sigma ~ C^0.26) gives -1.9%. Neither is measured.

This measures it. The cached resume files are pickled `SurveyGeometry` objects
carrying the window kernels AND the I integrals, so the covariances can be
re-derived in minutes -- the 2h per point was the kernels, not the assembly.

Three covariances, all fed through the SAME Fisher (`our_forecast` with
`cov_override`, theory/derivatives/marginalization held fixed), so every
difference in sigma comes from C alone:

    true(1.00)   geometry @ N=1.00, its own shot noise   -- the fiducial forecast
    true(0.35)   geometry @ N=0.35, its own shot noise   -- the truth at the
                                                            design-box boundary
    ff(0.35)     geometry @ N=1.00 (FIDUCIAL kernels and I integrals) with the
                 N=0.35 shot noise substituted           -- what frame-fixing
                                                            the geometry gives

`true(0.35)` vs `true(1.00)` is the physical change across the design box, which
is expected and large. The number that matters for the architecture is
**ff(0.35) vs true(0.35)**: the error incurred by computing kernels once at
fiducial and reusing them, which is the whole question §107 was asked to settle.

Usage (from bao/, emulator env):
    python nsweep_sigma_impact.py
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "shapefit"))
warnings.filterwarnings("ignore")

_CACHE = Path.home() / "scratch" / "thecov_cache" / "nsweep"
_KLIM = (0.02, 0.2, 0.005)
_TRACER = "LRG2"


def _geom(n_factor):
    """Load a cached SurveyGeometry, restoring what pickling drops.

    Loggers are not picklable, so the unpickled object has no `.logger` and any
    property that logs -- `shotnoise` among them -- raises AttributeError.
    """
    import logging
    from tracer_forecast_emulator.bao.validate_thecov_survey_lrg2 import _load_randoms, _ZRANGE
    with open(_CACHE / f"lrg2_kernels_n{n_factor}.npz", "rb") as f:
        g = pickle.load(f)
    if not hasattr(g, "logger"):
        g.logger = logging.getLogger("SurveyGeometry")
    # The pickle carries the window kernels (the 2h) but NOT `_randoms`, and the
    # I integrals -- hence the shot noise and the whole normalization -- are
    # computed from the catalogue. Rebuilding it is a couple of minutes, and it
    # must be rebuilt at the SAME n_factor the kernels were computed at, or the
    # normalization and the kernels would describe different surveys.
    if not hasattr(g, "_randoms"):
        cat, _ = _load_randoms(_cosmo(), _ZRANGE, n_factor=n_factor)
        g._randoms = cat
    return g


_COSMO = []


def _cosmo():
    if not _COSMO:
        from desilike.theories.primordial_cosmology import get_cosmo
        from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
        from util import ntracers
        theta = ctd.sf_core._to_shapefit_cosmo_params(
            {**ctd.FID_SAMPLE, "N_tracers": ntracers(_TRACER, "dr1")})
        _COSMO.append(get_cosmo(("DESI", dict(theta))))
    return _COSMO[0]


def _cov_from(geom, P_ells, shotnoise=None):
    """Assemble the full 72x72 (ell 0,2) covariance from a loaded geometry."""
    import thecov.covariance as tc
    kmin, kmax, dk = _KLIM
    c = tc.GaussianCovariance(geom)
    c.set_kbins(kmin, kmax, dk)
    c.set_galaxy_pk_multipole(P_ells[0], 0, has_shotnoise=False)
    c.set_galaxy_pk_multipole(P_ells[1], 2)
    c.set_galaxy_pk_multipole(P_ells[2], 4)
    if shotnoise is not None:
        c.set_shotnoise(shotnoise)
    c.compute_covariance(ells=(0, 2, 4))
    b = lambda i, j: np.asarray(c.get_ell_cov(i, j).cov)
    C = np.block([[b(0, 0), b(0, 2)], [b(0, 2).T, b(2, 2)]])
    # thecov's estimator is ~7% asymmetric (§106); symmetrize before inverting.
    return 0.5 * (C + C.T)


def main() -> int:
    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
    from tracer_forecast_emulator.bao.validate_thecov_survey_lrg2 import _fiducial_multipoles

    kmin, kmax, dk = _KLIM
    k = np.arange(kmin + dk / 2, kmax, dk)
    print("[1/3] our fiducial multipoles ...", flush=True)
    P_ells, _, _, _ = _fiducial_multipoles(k)

    print("[2/3] re-deriving covariances from cached kernels ...", flush=True)
    g100, g035 = _geom(1.0), _geom(0.35)
    sn100 = float(g100.shotnoise)
    sn035 = float(g035.shotnoise)
    print(f"    shotnoise  N=1.00 {sn100:.2f}   N=0.35 {sn035:.2f}"
          f"   ratio {sn035 / sn100:.3f}  (1/0.35 = {1/0.35:.3f})")

    # `ours` is the CURRENT pipeline: fkp_analytic_cov, no window at all. It is
    # here so the two very different questions are not confused -- ours-vs-true
    # is the S106 bug (~3.5x in covariance), ff-vs-true is the cost of caching
    # kernels at fiducial (a few percent). They differ by ~100x.
    from tracer_forecast_emulator.bao import fkp_analytic_cov as fac
    from tracer_forecast_emulator.bao import config_space as _cs
    from util import ntracers, tracer_area
    slices, _ = _cs._nz_slices_nx(
        _TRACER, _cosmo(), tracer_area(_TRACER, "dr1"),
        float(ntracers(_TRACER, "dr1")), data_release="dr1")

    def _ours(nf):
        b = fac.fkp_analytic_cov(
            k=k, P_ells_in=P_ells, ells_in=(0, 2, 4), ells_obs=(0, 2),
            slices=fac.NZSlices(z_mid=slices.z_mid, nbar=slices.nbar * nf,
                                V=slices.V),
            P_FKP=fac.fkp_p0_for(_TRACER))
        return fac.assemble_full_cov(b, (0, 2))

    covs = {
        "true(1.00)": _cov_from(g100, P_ells),
        "true(0.35)": _cov_from(g035, P_ells),
        "ff(0.35)":   _cov_from(g100, P_ells, shotnoise=sn035),
        "ours(1.00)": _ours(1.0),
        "ours(0.35)": _ours(0.35),
    }
    for lab, C in covs.items():
        d = np.diag(C)[:k.size]
        print(f"    {lab:>10s}  median diag {np.median(d):.4e}")

    print("[3/3] same Fisher, three covariances ...", flush=True)
    names = ["sigma_qiso", "sigma_qap", "sigma_f_sigmar", "sigma_m"]
    out = {}
    for lab, C in covs.items():
        t = ctd.our_forecast(_TRACER, cov_override=C, theory="rept")["targets"]
        out[lab] = np.array([t[n] for n in names])

    print(f"\n{'variant':>12s} " + " ".join(f"{n[6:]:>11s}" for n in names))
    for lab, v in out.items():
        print(f"{lab:>12s} " + " ".join(f"{x:>11.5f}" for x in v))

    phys = out["true(0.35)"] / out["true(1.00)"]
    err = out["ff(0.35)"] / out["true(0.35)"]
    print(f"\n{'true.35/true1':>12s} " + " ".join(f"{x:>11.4f}" for x in phys)
          + "   <- physical change across the design box (expected, large)")
    print(f"{'ff/true @.35':>12s} " + " ".join(f"{x:>11.4f}" for x in err)
          + "   <- THE FRAME-FIXING ERROR")

    for nf in ("1.00", "0.35"):
        r = out[f"ours({nf})"] / out[f"true({nf})"]
        print(f"{'ours/true @'+nf:>13s} " + " ".join(f"{x:>11.4f}" for x in r)
              + "   <- NO WINDOW vs windowed (the S106 bug)")

    m = np.max(np.abs(err - 1))
    print(f"\n  worst frame-fixing error on any target: {100 * m:.2f}%")
    print("  (§107 propagated 1.9-3.5% from the diagonal ratio; this is the "
          "measured value)")
    print(f"  emulator's own precision is ~0.1%, so "
          + ("this NEEDS a correction in N." if m > 0.01 else
             "frame-fixing at fiducial is adequate."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
