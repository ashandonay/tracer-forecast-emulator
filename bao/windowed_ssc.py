"""Windowed super-sample covariance from thecov, against our unwindowed one.

§111: our `_ssc_cov` is an unwindowed construction -- sigma_b^2 R R^T with R
built from the unconvolved theory -- and pairing it with a windowed Gaussian
overshoots DESI on both axes (diagonal 1.289 vs 0.936 for the bare Gaussian,
nearest-neighbour 0.601 vs DESI's 0.550). The term is 9.3% of the UNWINDOWED
Gaussian for LRG1 but 35.7% of the windowed one, purely because the windowed
Gaussian is 3.8x smaller.

The open question is what the WINDOWED SSC actually is, and our term cannot
answer it because it has no window. thecov's `SuperSampleCovariance` can.

Not blocked on the NERSC kernels. The SSC uses the window POWER (W10/W12/W22
FFT moments, one 22-step pass) rather than the window KERNELS (5000 sampled
k-modes per bin, hours). Cached geometries already carry W12 and W22 -- the
Gaussian path computes them -- so only W10 is missing, and the moments are mesh
quantities independent of the k-binning, so old-grid geometries serve.

Bias inputs, and why neither is a fudge:

    ours     b2 = 0, g2 = 0 -- EXACTLY the point our Fisher expands about
             (REPT physical basis defaults b2p = bsp = 0.0, verified)
    thecov   g2 from the local Lagrangian approximation, b2 from the
             peak-background-split fit of arXiv:1511.01096 rescaled per
             arXiv:1812.03208 App. C.2

Both are computed from b1 alone; neither is tuned to DESI. They are reported
side by side so the b2 sensitivity is visible rather than buried in a choice --
if they bracket the answer loosely, that is itself the result.

Usage (from bao/, emulator env):
    python windowed_ssc.py --tracers LRG1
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

_FIT_KMIN, _KMAX, _DK = 0.02, 0.2, 0.005
_KERNEL_KMIN = 0.01


def _load_tracer_randoms(tracer, alpha_from_data=True):
    """Randoms catalogue for a tracer bin, at fiducial density."""
    import re
    from tracer_forecast_emulator.bao import fkp_analytic_cov as fac
    from tracer_forecast_emulator.shapefit.compare_to_desi import _DESI_SAMPLE
    from tracer_forecast_emulator.bao.thecov_kernels import _load_randoms

    m = re.match(r"(.+)_GCcomb_z([\d.]+)-([\d.]+)$", _DESI_SAMPLE[tracer])
    lss = Path.home() / "data" / "desi" / "lss_dr1"
    cat, alpha = _load_randoms(str(lss), m.group(1), float(m.group(2)),
                               float(m.group(3)), fac.fkp_p0_for(tracer), 1.0,
                               alpha_from_data=alpha_from_data)
    return (cat, alpha) if alpha_from_data else cat


def _fresh_geometry(tracer):
    """SurveyGeometry built from the randoms, with a working mesh."""
    import thecov.geometry as tg

    cat, alpha = _load_tracer_randoms(tracer)
    # kmodes_sampled is a KERNEL setting and irrelevant here -- the SSC uses the
    # window power, not the sampled-mode contraction.
    return tg.SurveyGeometry(randoms=cat, alpha=alpha, kmax_window=0.02,
                             kmodes_sampled=1, nthreads=None)


def _ssc(geom, k_ext, z_eff, b1, f, cosmo, b2=None, g2=None):
    """thecov windowed SSC on the kernel grid, sliced to the fit grid."""
    import thecov.covariance as tc

    c = tc.SuperSampleCovariance(geom)
    c.set_kbins(_KERNEL_KMIN, _KMAX, _DK, ells=(0, 2, 4))
    pk_interp = cosmo.get_fourier().pk_interpolator().to_1d(z=z_eff)
    # ARRAYS, not a callable. Given a callable and no dPk, thecov falls back to
    # `scipy.misc.derivative`, which scipy removed -- so the callable path is
    # simply dead in this environment. With arrays it builds an
    # InterpolatedUnivariateSpline and differentiates that instead.
    #
    # The grid has to span the sigma_b^2 integral, which runs 0 -> geometry.kmax
    # (the Nyquist of the window mesh, not the analysis kmax), so it is much
    # wider than the fit range.
    k_lin = np.logspace(-5, np.log10(max(float(geom.kmax) * 1.5, 1.0)), 4096)
    c.set_linear_matter_pk(np.asarray(pk_interp(k_lin)), k=k_lin)
    c.set_params(fgrowth=f, b1=b1, b2=b2, g2=g2)
    c.compute_covariance(ells=(0, 2, 4))
    b = lambda i, j: np.asarray(c.get_ell_cov(i, j).cov)
    C = np.block([[b(0, 0), b(0, 2)], [b(0, 2).T, b(2, 2)]])
    C = 0.5 * (C + C.T)

    n_ext = k_ext.size
    off = int(round((_FIT_KMIN - _KERNEL_KMIN) / _DK))
    n_fit = int(round((_KMAX - _FIT_KMIN) / _DK))
    idx = np.concatenate([np.arange(off, off + n_fit) + blk * n_ext
                          for blk in range(2)])
    return C[np.ix_(idx, idx)], c.params


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracers", nargs="+", default=["LRG1"])
    args = p.parse_args()

    # NOT `import core as sf_core`: that binds shapefit's core to
    # sys.modules['core'], and bao/config_space.py then does `import core` and
    # gets the wrong one (AttributeError on ANISO_EMULATOR_TARGET_NAMES).
    # compare_to_desi already exposes it under a non-colliding name.
    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
    sf_core = ctd.sf_core
    from tracer_forecast_emulator.bao import windowed_cov as wcov
    from tracer_forecast_emulator.bao import window_factor_per_tracer as wf
    from util import ntracers

    k_ext = np.arange(_KERNEL_KMIN + _DK / 2, _KMAX, _DK)

    for t in args.tracers:
        print(f"\n=== {t} ===", flush=True)
        theta = sf_core._to_shapefit_cosmo_params(
            {**ctd.FID_SAMPLE, "N_tracers": ntracers(t, "dr1")})
        info = sf_core.build_shapefit_likelihood(
            N_tracers=float(ntracers(t, "dr1")), theta_cosmo=theta, tracer_bin=t)
        z_eff = float(info["z_eff"])
        nk = len(info["observable"].k[0])

        from desilike.theories.primordial_cosmology import get_cosmo
        cosmo = get_cosmo(("DESI", dict(theta)))
        f = float(cosmo.get_background().growth_rate(z_eff))
        # thecov wants the LINEAR bias. REPT's physical basis carries
        # b1p = b1 * sigma_r, and sigma_r = f_sigmar_fid / f, so b1 falls out of
        # quantities the builder already returns -- no second convention to keep
        # in sync. Checks against `--check pk`'s b1_fid (LRG1: 1.907).
        sigma_r = float(info["f_sigmar_fid"]) / f
        b1 = float(info["params"]["b1p"]) / sigma_r

        # A FRESH geometry, not the cached kernel pickle. The pickle drops
        # `_mesh` along with `_randoms`, `logger` and `tqdm`, and without the
        # mesh no new FFT can be computed -- so W10, which the Gaussian path
        # never needs, cannot be added to a cached file. Rebuilding from the
        # randoms costs all three moment passes (~8 min for LRG1) instead of
        # one, and needs no kernels at all, which is why this is not blocked on
        # the NERSC jobs.
        # Cached once computed: `get_window_power_interpolators` returns early
        # when `_window_power` is already set, so the reload needs no mesh --
        # which is just as well, since the pickle drops it.
        import logging
        import pickle
        from util import thecov_kernels_dir
        _cache = thecov_kernels_dir() / f"ssc_windowpower_{t}.npz"
        t0 = time.time()
        if _cache.exists():
            geom = pickle.load(open(_cache, "rb"))
            if not hasattr(geom, "logger"):
                geom.logger = logging.getLogger("SurveyGeometry")
            # The SSC normalises by I('32')/I('22')/I('10'), all sums over the
            # catalogue, so the randoms have to come back even though the
            # expensive part (the FFT moments) is cached. ~5 s for LRG1.
            if not hasattr(geom, "_randoms"):
                geom._randoms = _load_tracer_randoms(t)[0]
            print(f"  window power from cache ({_cache.name})", flush=True)
        else:
            print(f"  window power (W10/W12/W22 moments, ~5 min) ...", flush=True)
            geom = _fresh_geometry(t)
            # Deliberately NOT setting the geometry's kbins first.
            # `compute_window_power` self-initialises them to
            # (0, knyquist, kfun) -- the fine mesh grid the window power is
            # defined on. Forcing the 38-bin analysis grid leaves most bins
            # empty and the resulting NaNs make the spline fail with "x must be
            # increasing". The COVARIANCE's kbins are set separately, on the
            # SuperSampleCovariance object, and are the analysis grid.
            geom.get_window_power_interpolators()
            geom.save(str(_cache))
            print(f"    {time.time()-t0:.0f}s, cached to {_cache.name}", flush=True)

        P_ext, _, _ = wf._multipoles_and_slices(t, k_ext)
        C_gw = wcov.windowed_gaussian_cov(
            t, P_ext, (0, 2), fit_kmin=_FIT_KMIN, kmax=_KMAX, dk=_DK,
            kernel_kmin=_KERNEL_KMIN)
        C_gu = info["cov_components"]["C_gauss"]
        C_ours = info["cov_components"]["C_SSC"]

        print(f"  b1={b1:.3f}  f={f:.4f}  z_eff={z_eff:.3f}")
        rows = {}
        for tag, kw in (("b2=g2=0 (our fiducial)", dict(b2=0.0, g2=0.0)),
                        ("thecov PBS + local-Lagr", dict())):
            C_ssc, par = _ssc(geom, k_ext, z_eff, b1, f, cosmo, **kw)
            rows[tag] = C_ssc
            print(f"    {tag:>26s}  b2={par['b2']:+.3f} g2={par['g2']:+.3f}  "
                  f"SSC/Gauss_win {np.median(np.diag(C_ssc)[:nk]/np.diag(C_gw)[:nk]):.4f}",
                  flush=True)
        print(f"    {'ours (unwindowed _ssc_cov)':>26s}  b2=+0.000 g2=+0.000  "
              f"SSC/Gauss_win {np.median(np.diag(C_ours)[:nk]/np.diag(C_gw)[:nk]):.4f}"
              f"   (SSC/Gauss_unwin {np.median(np.diag(C_ours)[:nk]/np.diag(C_gu)[:nk]):.4f})")

        # what each choice does to the total against DESI
        C_desi = ctd.read_desi_cov(ctd._cov_path(t, False, False),
                                   ctd.our_forecast(t, theory="rept")["k_edges"])
        print(f"\n  {'total vs DESI':>26s}  {'diag':>8s}  {'nearest-nbr':>12s}")
        def _nn(C):
            d = np.sqrt(np.clip(np.diag(C), 1e-300, None)); R = C/np.outer(d, d)
            return float(np.mean([R[b*nk+i, b*nk+i+1] for b in range(2)
                                  for i in range(nk-1)]))
        for tag, C in (("windowed Gaussian only", C_gw),
                       ("+ ours (unwindowed)", C_gw + C_ours),
                       *[(f"+ thecov [{tg}]", C_gw + C) for tg, C in rows.items()]):
            print(f"  {tag:>26s}  "
                  f"{np.median(np.diag(C)[:nk]/np.diag(C_desi)[:nk]):>8.3f}  "
                  f"{_nn(C):>12.3f}")
        print(f"  {'DESI':>26s}  {1.0:>8.3f}  {_nn(C_desi):>12.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
