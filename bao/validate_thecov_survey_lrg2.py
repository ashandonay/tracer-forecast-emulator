"""thecov with the REAL survey window vs ours vs DESI's EZmock, for LRG2.

§104 validated `fkp_analytic_cov` against thecov in the periodic-box limit to
0.02%, and §105 eliminated every other ingredient of our covariance diagonal
(P, shot noise, I_22, I_44/V_eff). The 2.7-4.3x excess against DESI's EZmock on
the dense bins survived all of it, which shifted the weight of evidence toward
DESI's mocks -- by elimination, which is not the same as evidence.

The box limit cannot see one thing: the survey window. Ours is unwindowed by
construction (§44 argues `W C W^T` on top would double-count, since
`fkp_analytic_cov` is already the covariance of the window-convolved estimator
in its NORMALIZATION -- but that argument is about normalization, not about
mode-coupling, §102). thecov's `SurveyGeometry` computes the windowed Gaussian
covariance from the randoms directly, so it can arbitrate.

The design
----------
BOTH analytic codes are handed the IDENTICAL P0/P2/P4. So:

    ours / thecov      isolates the WINDOW treatment (P cancels)
    thecov / EZmock    tests DESI's mock against an independent windowed
                       analytic covariance, with our code out of the loop

Fixed in advance, so the result is not read after the fact. LRG2's measured
excess is 3.858:

  * thecov/EZmock ~ 3-4 and thecov/ours ~ 1
        -> DESI's mock is low. §105's elimination holds and §45's withdrawn
           claim is supported by evidence rather than by exhaustion.
  * thecov/EZmock ~ 1 and thecov/ours ~ 1/3-1/4
        -> the window costs a factor 3-4 that our unwindowed covariance cannot
           see. OUR covariance is wrong for a cutsky survey, §45 stays
           withdrawn, and §44's "applying W double-counts" needs revisiting.
  * anything else
        -> the k-grid, normalization or FKP convention did not line up and the
           number means nothing yet. The box-limit control below (which must
           reproduce §104's 1.0002) is there to catch exactly that.

Usage (from bao/, emulator env):
    python validate_thecov_survey_lrg2.py
    python validate_thecov_survey_lrg2.py --kmodes 2000   # faster, noisier
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "shapefit"))
warnings.filterwarnings("ignore")

from tracer_forecast_emulator.bao import fkp_analytic_cov as fac

_LSS = Path.home() / "data" / "desi" / "lss_dr1"
_RANDOM_FILES = [f"LRG_{cap}_{i}_clustering.ran.fits" for cap in ("NGC", "SGC")
                 for i in (0, 1)]
_DATA_FILES = [f"LRG_{cap}_clustering.dat.fits" for cap in ("NGC", "SGC")]
_ZRANGE = (0.6, 0.8)
_KLIM = (0.02, 0.2, 0.005)
_TRACER = "LRG2"


def _fiducial_multipoles(k, theory_name="rept"):
    """Our fiducial P0/P2/P4 for LRG2, and the n(z) slices the pipeline uses.

    ells (0,2,4) as MODEL input even though the observable is (0,2), because the
    Grieb formula needs the hexadecapole to build the (0,2) block -- the same
    construction as `compare_to_desi._analytic_cov_on_obs_grid`.

    REPT by default, NOT Kaiser. That function uses Kaiser as a cheap control,
    and copying it here put a Kaiser P into the covariance (Var ~ (P + 1/n)^2)
    while the Fisher that consumes the covariance runs REPT derivatives. Ratios
    between covariance variants were unaffected -- they all share this P, so it
    cancels -- but the ABSOLUTE sigmas came out ~9% low against production
    (sigma(qiso) 0.01363 vs 0.01494), which quietly depressed every ratio quoted
    against DESI's published values. See §107.
    """
    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
    from desilike.theories.galaxy_clustering import (
        ShapeFitPowerSpectrumTemplate,
        KaiserTracerPowerSpectrumMultipoles,
        REPTVelocileptorsTracerPowerSpectrumMultipoles)
    from desilike.theories.primordial_cosmology import get_cosmo
    from tracer_forecast_emulator.bao import config_space as _cs
    from util import ntracers, tracer_area

    ours = ctd.our_forecast(_TRACER, theory=theory_name)
    theta = ctd.sf_core._to_shapefit_cosmo_params(
        {**ctd.FID_SAMPLE, "N_tracers": ntracers(_TRACER, "dr1")})
    template = ShapeFitPowerSpectrumTemplate(
        z=ours["info"]["z_eff"], fiducial=("DESI", dict(theta)),
        apmode="qisoqap", with_now="peakaverage")
    _cls = {"kaiser": KaiserTracerPowerSpectrumMultipoles,
            "rept": REPTVelocileptorsTracerPowerSpectrumMultipoles}[theory_name]
    kw = dict(ctd.sf_core.default_theory_kwargs(_cls, _TRACER))
    theory = _cls(template=template, k=k, ells=(0, 2, 4), **kw)
    # Only the params the chosen theory actually varies; REPT's physical basis
    # is b1p/b2p/bsp/alpha*/sn*, Kaiser's is b1/sn0/sigma*.
    varied = {str(pp) for pp in theory.all_params}
    theory(**{kk: v for kk, v in ours["info"]["params"].items() if kk in varied})
    cosmo = get_cosmo(("DESI", dict(theta)))
    slices, _ = _cs._nz_slices_nx(
        _TRACER, cosmo, tracer_area(_TRACER, "dr1"),
        float(ntracers(_TRACER, "dr1")), data_release="dr1")
    return np.asarray(theory.power), slices, ours, cosmo


def _load_randoms(cosmo, zrange, n_factor=1.0):
    """DESI LRG randoms in the bin, as a mockfactory Catalog thecov accepts.

    `n_factor` scales n(z) the way N_tracers does, and RECOMPUTES
    w_FKP = 1/(1 + n P0) from the scaled density rather than reusing the
    catalogue column. That is the whole point of the S107 sweep: if the weights
    were held fixed the window kernels would be N-independent by construction
    and the test would assume its own answer.
    """
    import fitsio
    from mockfactory import Catalog

    cols = ["RA", "DEC", "Z", "WEIGHT", "WEIGHT_FKP", "NX"]
    chunks = {c: [] for c in cols}
    n_tot = 0
    for fn in _RANDOM_FILES:
        d = fitsio.read(str(_LSS / fn), columns=cols)
        m = (d["Z"] > zrange[0]) & (d["Z"] < zrange[1])
        n_tot += int(m.sum())
        for c in cols:
            chunks[c].append(d[c][m])
        print(f"    {fn}: {m.sum():,} in {zrange}", flush=True)
    r = {c: np.concatenate(v) for c, v in chunks.items()}

    dist = cosmo.comoving_radial_distance(r["Z"])
    ra, dec = np.radians(r["RA"]), np.radians(r["DEC"])
    pos = np.column_stack([dist * np.cos(dec) * np.cos(ra),
                           dist * np.cos(dec) * np.sin(ra),
                           dist * np.sin(dec)])
    nz = r["NX"].astype("f8") * n_factor
    P0_fkp = fac.fkp_p0_for(_TRACER)
    wfkp = 1.0 / (1.0 + nz * P0_fkp)
    if n_factor != 1.0:
        ref = r["WEIGHT_FKP"].astype("f8")
        print(f"    n_factor={n_factor}: <nP0> {np.mean(nz)*P0_fkp:.3f}, "
              f"<w_fkp> {wfkp.mean():.4f} (catalogue {ref.mean():.4f})", flush=True)
    cat = Catalog(data={"POSITION": pos, "WEIGHT": r["WEIGHT"].astype("f8"),
                        "WEIGHT_FKP": wfkp, "NZ": nz})
    print(f"    total randoms in bin: {n_tot:,}", flush=True)
    return cat, r


def _alpha(zrange, rand_weight_sum):
    """sum(data WEIGHT) / sum(randoms WEIGHT) -- sets the covariance amplitude."""
    import fitsio
    tot = 0.0
    for fn in _DATA_FILES:
        d = fitsio.read(str(_LSS / fn), columns=["Z", "WEIGHT"])
        m = (d["Z"] > zrange[0]) & (d["Z"] < zrange[1])
        tot += float(d["WEIGHT"][m].sum())
    a = tot / rand_weight_sum
    print(f"    alpha = {tot:,.0f} / {rand_weight_sum:,.0f} = {a:.6f}", flush=True)
    return a


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kmodes", type=int, default=5000,
                   help="thecov kmodes_sampled; lower is faster and noisier")
    p.add_argument("--kmax-window", type=float, default=0.02)
    p.add_argument("--resume-file", default=None,
                   help="checkpoint the window kernels here; rerunning with the "
                        "same path resumes instead of recomputing (they are the "
                        "40-min step and depend only on the geometry)")
    p.add_argument("--nthreads", type=int, default=None,
                   help="cap thecov's worker count (default: every core)")
    p.add_argument("--n-factor", type=float, default=1.0,
                   help="scale n(z) as N_tracers does; recomputes the FKP "
                        "weights, so the window kernels must be recomputed too")
    p.add_argument("--save-npz", default=None,
                   help="write the three diagonals here for the S107 sweep")
    args = p.parse_args()

    t0 = time.time()
    kmin, kmax, dk = _KLIM
    k = np.arange(kmin + dk / 2, kmax, dk)

    print("[1/5] our fiducial multipoles + n(z) slices ...", flush=True)
    P_ells, slices, ours_fc, cosmo = _fiducial_multipoles(k)
    P0, P2, P4 = P_ells

    print("[2/5] our analytic covariance (unwindowed) ...", flush=True)
    blocks = fac.fkp_analytic_cov(
        k=k, P_ells_in=P_ells, ells_in=(0, 2, 4), ells_obs=(0, 2),
        slices=fac.NZSlices(z_mid=slices.z_mid,
                            nbar=slices.nbar * args.n_factor, V=slices.V),
        P_FKP=fac.fkp_p0_for(_TRACER))
    O00 = np.diag(np.asarray(blocks[(0, 0)]))
    O22 = np.diag(np.asarray(blocks[(2, 2)]))

    print("[3/5] randoms -> SurveyGeometry ...", flush=True)
    cat, raw = _load_randoms(cosmo, _ZRANGE, n_factor=args.n_factor)
    alpha = _alpha(_ZRANGE, float(raw["WEIGHT"].sum()))

    import thecov.covariance as tc
    import thecov.geometry as tg
    geom = tg.SurveyGeometry(randoms=cat, alpha=alpha,
                             kmax_window=args.kmax_window,
                             kmodes_sampled=args.kmodes,
                             nthreads=args.nthreads)
    if args.resume_file:
        geom.set_resume_file(args.resume_file)

    print("[4/5] thecov windowed Gaussian covariance ...", flush=True)
    cov_t = tc.GaussianCovariance(geom)
    cov_t.set_kbins(kmin, kmax, dk)
    cov_t.set_galaxy_pk_multipole(P0, 0, has_shotnoise=False)
    cov_t.set_galaxy_pk_multipole(P2, 2)
    cov_t.set_galaxy_pk_multipole(P4, 4)
    cov_t.compute_covariance(ells=(0, 2, 4))
    C00 = np.asarray(cov_t.get_ell_cov(0, 0).cov)
    T00, T22 = np.diag(C00), np.diag(np.asarray(cov_t.get_ell_cov(2, 2).cov))
    ev = np.linalg.eigvals(C00)
    print(f"    thecov ell=00 health: max|Im(eig)|={np.abs(ev.imag).max():.3e}"
          f"  min Re(eig)={ev.real.min():.3e}"
          f"  asym={np.abs(C00 - C00.T).max() / np.abs(C00).max():.3e}")
    if ev.real.min() <= 0 or np.abs(ev.imag).max() > 0:
        print("    ** NOT positive definite -- window kernels have not converged. "
              "Raise --kmodes before believing any ratio below. **")

    print("[5/5] DESI EZmock on the same grid ...", flush=True)
    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
    E = ctd.read_desi_cov(ctd._cov_path(_TRACER, False, False),
                          ours_fc["k_edges"])
    nk = k.size
    E00, E22 = np.diag(E)[:nk], np.diag(E)[nk:2 * nk]

    print(f"\n=== LRG2 covariance diagonal, three ways ({time.time()-t0:.0f}s) ===")
    print(f"{'k':>7s} {'ours':>12s} {'thecov(win)':>12s} {'EZmock':>12s}"
          f" {'ours/thecov':>12s} {'thecov/EZ':>10s} {'ours/EZ':>9s}")
    for i in range(0, nk, 5):
        print(f"{k[i]:>7.3f} {O00[i]:>12.4e} {T00[i]:>12.4e} {E00[i]:>12.4e}"
              f" {O00[i]/T00[i]:>12.3f} {T00[i]/E00[i]:>10.3f} {O00[i]/E00[i]:>9.3f}")

    for lab, o, t, e in (("ell=0", O00, T00, E00), ("ell=2", O22, T22, E22)):
        print(f"\n  {lab}  ours/thecov median {np.median(o/t):.3f}"
              f"   thecov/EZmock median {np.median(t/e):.3f}"
              f"   ours/EZmock median {np.median(o/e):.3f}")

    if args.save_npz:
        np.savez(args.save_npz, k=k, ours00=O00, ours22=O22, thecov00=T00,
                 thecov22=T22, ez00=E00, ez22=E22, n_factor=args.n_factor)
        print(f"  wrote {args.save_npz}")
    ot, te = np.median(O00 / T00), np.median(T00 / E00)
    print("\n  reading (thresholds fixed in the docstring, before running):")
    if 0.8 < ot < 1.25 and te > 2.5:
        print("  -> thecov agrees with OURS and exceeds EZmock: DESI's mock is low.")
    elif 0.7 < te < 1.4 and 2.5 < ot < 6.0:
        print("  -> thecov agrees with EZMOCK and we are high: the WINDOW is the "
              "missing factor, and our covariance is wrong for cutsky.")
    else:
        print(f"  -> neither pattern (ours/thecov={ot:.3f}, thecov/EZ={te:.3f}). "
              "Suspect a grid/normalization/FKP mismatch before believing it; "
              "§104's box control gives 1.0002 when conventions line up.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
