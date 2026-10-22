"""The window factor per tracer: ours (unwindowed) vs thecov (windowed).

§106 measured ours/thecov = 3.77 for LRG2 and called it "the window". §105 had
flagged that thecov's `SurveyGeometry` supplies the window AND its own
multi-slice FKP weighting, while `fkp_analytic_cov` does the weighting from
n(z) slices and omits the window -- so the ratio conflates two things and §106
did not separate them.

Six tracers do separate them, because volume and n̄P₀ do not vary together:

    tracer   V (Gpc/h)^3   n̄P₀
    BGS           0.94     2.2
    LRG1          1.79     3.7
    LRG2          2.78     3.9
    LRG3          5.73     ~2
    ELG2         12.4      0.6
    QSO          32.3      0.21

  * factor DECREASING with volume   -> mode coupling, i.e. genuinely the window.
    A larger survey has a narrower window in k and less coupling.
  * factor tracking n̄P₀             -> the FKP/slicing treatment, not the
    window. §105's untested piece.
  * factor ~constant across all six -> neither. With 34x in volume and 19x in
    density that would point at a normalisation or convention mismatch between
    the two codes, which would undercut §106 entirely.

Everything is evaluated at N=1.0 (fiducial density). Both covariances get the
IDENTICAL P0/P2/P4 for that tracer, so the theory cancels in the ratio.

Usage (from bao/, emulator env):
    python window_factor_per_tracer.py
    python window_factor_per_tracer.py --tracers BGS LRG1 LRG2
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import logging
import pickle
import re
import sys
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "shapefit"))
warnings.filterwarnings("ignore")

_KERNELS = (Path.home() / "scratch" / "bedcosmo" / "num_tracers" / "emulator"
            / "shapefit" / "thecov_kernels")
_LSS = Path.home() / "data" / "desi" / "lss_dr1"
_KLIM = (0.02, 0.2, 0.005)
# Kernel-grid kmin, a bin below the FIT kmin in _KLIM. thecov miscounts the
# first bin of its own enumeration (§110), so the kernels are built lower and
# the fit range is sliced out of them.
_KERNEL_KMIN = 0.01
# Geometric shell volumes, shapefit CHANGELOG §45 Table (h^3 corrected).
_VGEOM = {"BGS": 0.944, "LRG1": 1.791, "LRG2": 2.775,
          "LRG3": 5.733, "ELG2": 12.392, "QSO": 32.294}


def _tracer_spec(tracer):
    """(parent catalogue, zmin, zmax, FKP pivot) for a tracer bin."""
    from tracer_forecast_emulator.bao import fkp_analytic_cov as fac
    from tracer_forecast_emulator.shapefit.compare_to_desi import _DESI_SAMPLE
    m = re.match(r"(.+)_GCcomb_z([\d.]+)-([\d.]+)$", _DESI_SAMPLE[tracer])
    return m.group(1), float(m.group(2)), float(m.group(3)), fac.fkp_p0_for(tracer)


def _multipoles_and_slices(tracer, k):
    """Our fiducial P0/P2/P4 (REPT) and the pipeline's n(z) slices."""
    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
    from desilike.theories.galaxy_clustering import (
        ShapeFitPowerSpectrumTemplate,
        REPTVelocileptorsTracerPowerSpectrumMultipoles as _REPT)
    from desilike.theories.primordial_cosmology import get_cosmo
    from tracer_forecast_emulator.bao import config_space as _cs
    from util import ntracers, tracer_area

    ours = ctd.our_forecast(tracer, theory="rept")
    theta = ctd.sf_core._to_shapefit_cosmo_params(
        {**ctd.FID_SAMPLE, "N_tracers": ntracers(tracer, "dr1")})
    template = ShapeFitPowerSpectrumTemplate(
        z=ours["info"]["z_eff"], fiducial=("DESI", dict(theta)),
        apmode="qisoqap", with_now="peakaverage")
    kw = dict(ctd.sf_core.default_theory_kwargs(_REPT, tracer))
    theory = _REPT(template=template, k=k, ells=(0, 2, 4), **kw)
    varied = {str(p) for p in theory.all_params}
    theory(**{kk: v for kk, v in ours["info"]["params"].items() if kk in varied})
    cosmo = get_cosmo(("DESI", dict(theta)))
    slices, _ = _cs._nz_slices_nx(
        tracer, cosmo, tracer_area(tracer, "dr1"),
        float(ntracers(tracer, "dr1")), data_release="dr1")
    return np.asarray(theory.power), slices, cosmo


def _geometry(tracer, n_factor, cosmo, kernel_kmin=_KERNEL_KMIN):
    """Cached kernels, with the randoms reattached (the pickle drops them, and
    the I integrals are sums over the catalogue).

    Corrected kernels carry the grid in the filename (`..._kmin0.01.npz`), which
    is what keeps a re-run from resuming off an old-grid file (§110). Falls back
    to the un-suffixed name so the pre-fix numbers stay reproducible; the grid
    check below then warns.
    """
    from tracer_forecast_emulator.bao.thecov_kernels import _load_randoms
    f = _KERNELS / f"kernels_{tracer}_n{n_factor}_kmin{kernel_kmin:g}.npz"
    if not f.exists():
        f = _KERNELS / f"kernels_{tracer}_n{n_factor}.npz"
    g = pickle.load(open(f, "rb"))
    # A time-limited job leaves a RESUMABLE checkpoint, not a broken file: the
    # uncomputed k-bin rows are still at their NaN sentinel. thecov contracts it
    # without complaint and the ratio comes back finite but wrong, so refuse it
    # here rather than downstream. (LRG3 and ELG2 were sitting at 12/36 and
    # 26/36 rows remaining when this check was added.)
    W = np.asarray(g.WinKernel)
    todo = int((~np.isfinite(W[:, 0, 0, 0])).sum())
    if todo:
        raise RuntimeError(
            f"{f.name}: {todo}/{W.shape[0]} k-bin rows uncomputed -- this is a "
            f"partial checkpoint, not finished kernels. Resume the NERSC job "
            f"and re-pull.")
    # WARN, do not raise: §108's factors were measured on kmin=0.02 kernels,
    # whose first bin thecov miscounts (§110). Those numbers are medians over 36
    # bins and one bin does not move them, so this script stays reproducible --
    # but anything reading its FIRST BIN is reading a corrupted value.
    from tracer_forecast_emulator.bao.thecov_kernels import validate_kernel_grid
    validate_kernel_grid(g, _KLIM[0], _KLIM[1], _KLIM[2], kmodes=5000,
                         label=f.name, strict=False)
    if not hasattr(g, "logger"):
        g.logger = logging.getLogger("SurveyGeometry")
    if not hasattr(g, "_randoms"):
        parent, zmin, zmax, p0 = _tracer_spec(tracer)
        # n_factor stays a STRING for the filename (kernels_LRG2_n1.0.npz), so
        # cast for the arithmetic.
        cat, _ = _load_randoms(str(_LSS), parent, zmin, zmax, p0,
                               float(n_factor), alpha_from_data=False)
        g._randoms = cat
    return g


def _thecov_cov(geom, P_ells):
    import thecov.covariance as tc
    kmin, kmax, dk = _KLIM
    c = tc.GaussianCovariance(geom)
    c.set_kbins(kmin, kmax, dk)
    c.set_galaxy_pk_multipole(P_ells[0], 0, has_shotnoise=False)
    c.set_galaxy_pk_multipole(P_ells[1], 2)
    c.set_galaxy_pk_multipole(P_ells[2], 4)
    c.compute_covariance(ells=(0, 2, 4))
    b = lambda i, j: np.asarray(c.get_ell_cov(i, j).cov)
    C = np.block([[b(0, 0), b(0, 2)], [b(0, 2).T, b(2, 2)]])
    return 0.5 * (C + C.T)      # thecov's estimator is ~7% asymmetric (§106)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracers", nargs="+",
                   default=["BGS", "LRG1", "LRG2"])
    p.add_argument("--n-factor", default="1.0")
    args = p.parse_args()

    from tracer_forecast_emulator.bao import fkp_analytic_cov as fac
    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd

    kmin, kmax, dk = _KLIM
    k = np.arange(kmin + dk / 2, kmax, dk)

    rows = []
    for t in args.tracers:
        print(f"[{t}] ...", flush=True)
        P_ells, slices, cosmo = _multipoles_and_slices(t, k)
        blocks = fac.fkp_analytic_cov(
            k=k, P_ells_in=P_ells, ells_in=(0, 2, 4), ells_obs=(0, 2),
            slices=slices, P_FKP=fac.fkp_p0_for(t))
        C_ours = fac.assemble_full_cov(blocks, (0, 2))
        C_win = _thecov_cov(_geometry(t, args.n_factor, cosmo), P_ells)

        nk = k.size
        r0 = np.diag(C_ours)[:nk] / np.diag(C_win)[:nk]
        r2 = np.diag(C_ours)[nk:] / np.diag(C_win)[nk:]
        nbar_P0 = float(np.average(slices.nbar, weights=slices.V)) * fac.fkp_p0_for(t)
        # what it costs in the four sigmas
        s_o = ctd.our_forecast(t, cov_override=C_ours, theory="rept")["targets"]
        s_w = ctd.our_forecast(t, cov_override=C_win, theory="rept")["targets"]
        names = ["sigma_qiso", "sigma_qap", "sigma_f_sigmar", "sigma_m"]
        sig = np.array([s_o[n] for n in names]) / np.array([s_w[n] for n in names])
        rows.append((t, _VGEOM[t], nbar_P0, np.median(r0), np.median(r2),
                     float(np.median(sig))))
        print(f"    ours/thecov  ell=0 {np.median(r0):.3f}  ell=2 {np.median(r2):.3f}"
              f"   sigma {np.median(sig):.3f}", flush=True)

    print(f"\n{'tracer':>6s} {'V':>7s} {'nbarP0':>7s} {'cov l=0':>8s} "
          f"{'cov l=2':>8s} {'sigma':>7s}")
    for t, V, nP, a, b, s in rows:
        print(f"{t:>6s} {V:>7.2f} {nP:>7.2f} {a:>8.3f} {b:>8.3f} {s:>7.3f}")

    if len(rows) >= 3:
        V = np.array([r[1] for r in rows]); nP = np.array([r[2] for r in rows])
        f0 = np.array([r[3] for r in rows])
        from scipy.stats import spearmanr
        print(f"\n  spearman(factor, volume) = {spearmanr(V, f0).statistic:+.3f}"
              f"   (negative => window/mode-coupling)")
        print(f"  spearman(factor, nbarP0) = {spearmanr(nP, f0).statistic:+.3f}"
              f"   (positive => FKP/slicing treatment)")
        print(f"  spread: {f0.min():.3f}-{f0.max():.3f} "
              f"(x{f0.max()/f0.min():.2f}) over {V.max()/V.min():.1f}x in volume")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
