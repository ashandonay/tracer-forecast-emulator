#!/usr/bin/env python
"""Measure each bin's galaxy bias from DR1 and write `clustering_amplitude.csv`.

`tracer_forecast_emulator/clustering.py` holds the height of the galaxy power
spectrum at the measured one, and this table carries that height: the linear b1
that fits the DR1 power spectrum at DESI's fiducial cosmology and the bin's z_ref.
b1 and the fiducial matter power are degenerate in it, so the b1 is a way to write
the height down, not a bias measurement that assumes the fiducial is true.

Every bin gets the same fit: P0 + P2 over 0.02 < k < 0.20 h/Mpc, velocileptors'
REPT with the template fixed at the fiducial and DESI's full-shape nuisance terms
and priors, convolved with the bin's survey window. The spectra are

  * DESI's published full-shape likelihood files (spectrum, window, covariance)
    for BGS, LRG1, LRG2, LRG3, ELG2 and QSO;
  * our own measurement for LRG3_ELG1, the 0.8 < z < 1.1 LRG + ELG sample DESI uses
    for BAO and publishes no power spectrum for: pypower on the DR1 catalogs and
    randoms, with the catalogs' weights (the ELGs' and LRGs' relative bias weights
    included, as in the BAO measurement) and the thecov covariance the forecast uses.

`--spectrum LRG3` runs the second route on a bin that has both, which is the check
of it: compare `--fit LRG3 --own` with `--fit LRG3`.

    python make_clustering_amplitude.py --spectrum LRG3_ELG1   # catalogs -> P(k), window
    python make_clustering_amplitude.py                        # fit all, compare with the table
    python make_clustering_amplitude.py --install              # fit all, write the table
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

from tracer_forecast_emulator.util import data_root, reference_table_path  # noqa: E402

CAT_DIR = Path.home() / "data" / "desi" / "lss_dr1"
# Bins measurable from the catalogs: (catalog stem, z range).
CATALOGS = {
    "LRG3": ("LRG", (0.8, 1.1)),
    "LRG3_ELG1": ("LRG+ELG_LOPnotqso", (0.8, 1.1)),
}
# The bins whose table entry comes from our own spectrum.
OWN = ("LRG3_ELG1",)
TRACERS = ("BGS", "LRG1", "LRG2", "LRG3", "LRG3_ELG1", "ELG2", "QSO")
KMIN, KMAX, DK = 0.02, 0.20, 0.005


def spectrum_dir() -> Path:
    return data_root() / "clustering_spectra"


def _catalog(files, zrange, cosmo):
    """Comoving positions [Mpc/h] and WEIGHT x WEIGHT_FKP of the objects in zrange."""
    import fitsio
    pos, weight = [], []
    for f in files:
        d = fitsio.read(str(CAT_DIR / f), columns=["RA", "DEC", "Z", "WEIGHT", "WEIGHT_FKP"])
        d = d[(d["Z"] > zrange[0]) & (d["Z"] < zrange[1])]
        r = np.asarray(cosmo.comoving_radial_distance(d["Z"]))
        ra, dec = np.radians(d["RA"]), np.radians(d["DEC"])
        pos.append(np.column_stack([r * np.cos(dec) * np.cos(ra),
                                    r * np.cos(dec) * np.sin(ra), r * np.sin(dec)]))
        weight.append(d["WEIGHT"].astype("f8") * d["WEIGHT_FKP"])
    return np.concatenate(pos), np.concatenate(weight)


def measure_spectrum(tracer: str) -> None:
    """P0, P2, P4 and the window of each cap, saved under `spectrum_dir()`.

    The caps are measured separately, so each has its own random normalization."""
    from pypower import CatalogFFTPower, CatalogSmoothWindow, PowerSpectrumSmoothWindow
    from tracer_forecast_emulator.bao.core import _fiducial_cosmo

    stem, zrange = CATALOGS[tracer]
    out = spectrum_dir()
    out.mkdir(parents=True, exist_ok=True)
    cosmo = _fiducial_cosmo()
    for cap in ("NGC", "SGC"):
        dpos, dw = _catalog([f"{stem}_{cap}_clustering.dat.fits"], zrange, cosmo)
        rpos, rw = _catalog([f"{stem}_{cap}_{i}_clustering.ran.fits" for i in (0, 1)],
                            zrange, cosmo)
        extent = float((rpos.max(axis=0) - rpos.min(axis=0)).max())
        box = max(6000.0, 1.15 * extent)
        nmesh = int(np.ceil(box / 7.0 / 32) * 32)       # 7 Mpc/h cells: k_Nyq = 0.45
        common = dict(los="firstpoint", position_type="pos", resampler="tsc", interlacing=2)
        poles = CatalogFFTPower(
            data_positions1=dpos, data_weights1=dw, randoms_positions1=rpos,
            randoms_weights1=rw, edges=np.arange(0.0, 0.4001, DK), ells=(0, 2, 4),
            boxsize=box, nmesh=nmesh, dtype="f4", **common).poles
        windows = [CatalogSmoothWindow(
            randoms_positions1=rpos, randoms_weights1=rw, power_ref=poles,
            edges={"step": 2 * np.pi / b}, projs=(0, 2, 4, 6, 8), boxsize=b, nmesh=256,
            dtype="f8", **common).poles for b in (60000.0, 20000.0, max(5000.0, 1.25 * extent))]
        PowerSpectrumSmoothWindow.concatenate_x(*windows, frac_nyq=0.9).save(
            str(out / f"win_{tracer}_{cap}.npy"))
        poles.save(str(out / f"pk_{tracer}_{cap}.npy"))
        print(f"{tracer} {cap}: {len(dpos):,} galaxies, {len(rpos):,} randoms", flush=True)


def own_data(tracer: str):
    """(data, covariance, window, theory k, theory ells, k) from our measurement.

    NGC and SGC are averaged with their normalizations as weights, window alike."""
    from pypower import (PowerSpectrumMultipoles, PowerSpectrumSmoothWindow,
                         PowerSpectrumSmoothWindowMatrix)
    from tracer_forecast_emulator.bao import core
    from tracer_forecast_emulator.bao.windowed_cov import windowed_gaussian_cov
    from tracer_forecast_emulator.clustering import growth_rate
    from tracer_forecast_emulator.shapefit.window_matrix import _KHANKEL

    d = W = norm = 0.0
    for cap in ("NGC", "SGC"):
        files = [spectrum_dir() / f"{x}_{tracer}_{cap}.npy" for x in ("pk", "win")]
        for f in files:
            if not f.exists():
                raise FileNotFoundError(f"{f}: measure it with --spectrum {tracer}")
        poles = PowerSpectrumMultipoles.load(str(files[0]))
        k = np.asarray(poles.k)
        keep = (k > KMIN) & (k < KMAX)
        wm = PowerSpectrumSmoothWindowMatrix(
            k[keep], projsin=(0, 2, 4), projsout=(0, 2),
            window=PowerSpectrumSmoothWindow.load(str(files[1])),
            k=_KHANKEL, sep=1.0 / _KHANKEL[::-1], kin_lim=(1e-3, 0.4))
        w = float(np.real(poles.wnorm))
        d = d + w * np.concatenate([np.real(poles(ell=ell, complex=False))[keep]
                                    for ell in (0, 2)])
        W = W + w * np.asarray(wm.value).T
        norm += w
    k, kin = k[keep], np.asarray(wm.xin[0])
    # The covariance's own theory: linear Kaiser at a bias typical of the bin.
    analysis, kmax_grid = ("bao", 0.30) if tracer == "LRG3_ELG1" else ("shapefit", KMAX)
    fid, z = core._fiducial_cosmo(), _z_ref(tracer)
    fo = fid.get_fourier()
    f, b = growth_rate(fo, z), 1.7 if tracer == "LRG3_ELG1" else 2.2
    ke = np.arange(0.01 + DK / 2, kmax_grid, DK)
    p = core._linear_pk_1d(fo, z)(ke)
    poles_th = np.array([(b * b + 2 * b * f / 3 + f * f / 5) * p,
                         (4 * b * f / 3 + 4 * f * f / 7) * p, 8 * f * f / 35 * p])
    cov = windowed_gaussian_cov(tracer, poles_th, (0, 2), fit_kmin=KMIN, kmax=kmax_grid,
                                dk=DK, analysis=analysis)
    n, m = len(k), len(cov) // 2
    idx = np.concatenate([np.arange(n), m + np.arange(n)])
    return d / norm, cov[np.ix_(idx, idx)], W / norm, kin, (0, 2, 4), np.tile(k, 2)


def desi_data(tracer: str):
    """The same from DESI's published full-shape likelihood file."""
    import h5py
    from tracer_forecast_emulator.shapefit import compare_to_desi as c
    path = c.fs_bundle(tracer)
    win = c.read_desi_window(path)
    with h5py.File(path) as h:
        spec = c._spectrum_group(h)
        _, edges = c._read_observable_grid(spec)
        d = np.concatenate([spec[k]["value"][:] for k in sorted(spec) if k.isdigit()])
        cov = h["covariance/value"][:]
    n, k = len(d), edges.mean(axis=1)
    W = win["W"][:n]
    if win["n_extra"]:
        W = W[:, :-win["n_extra"]]          # systematic templates, not spectra
    return d, cov[:n, :n], W, win["th_k"], win["th_ells"], k


def _z_ref(tracer: str) -> float:
    from tracer_forecast_emulator.util import get_tracer_config
    return float(get_tracer_config(tracer, data_release="dr1")["z_eff"])


def fit_b1(tracer: str, own: bool, kmax: float = KMAX):
    """(b1, error, chi2, number of points) of the REPT fit at the fiducial template."""
    from desilike.theories.galaxy_clustering import (
        REPTVelocileptorsTracerPowerSpectrumMultipoles as REPT, ShapeFitPowerSpectrumTemplate)
    from scipy.optimize import least_squares
    from tracer_forecast_emulator.bao import core
    from tracer_forecast_emulator.shapefit.core import default_theory_kwargs

    d, cov, W, kin, ells, k = (own_data if own else desi_data)(tracer)
    z, fid = _z_ref(tracer), core._fiducial_cosmo()
    s8 = float(fid.get_fourier().sigma8_z(z, of="delta_cb"))
    template = ShapeFitPowerSpectrumTemplate(z=z, fiducial=fid, apmode="qisoqap",
                                             with_now="peakaverage")
    theory = REPT(template=template, k=kin, ells=ells, **default_theory_kwargs(REPT, tracer))
    theory(b1p=2.0 * s8)
    free = [p for p in theory.all_params
            if p.varied and str(p) not in ("qiso", "qap", "df", "dm")]
    names = [str(p) for p in free]
    gauss = [(i, float(p.value), float(p.prior.scale)) for i, p in enumerate(free)
             if getattr(p.prior, "dist", "") == "norm"]
    scale = np.full(len(free), 0.5)
    for i, _, s in gauss:
        scale[i] = s
    keep = k < kmax
    L = np.linalg.inv(np.linalg.cholesky(cov[np.ix_(keep, keep)]))

    def residual(x):
        model = W @ np.asarray(theory(**dict(zip(names, x)))).ravel()
        return np.concatenate([L @ (model - d)[keep], [(x[i] - m) / s for i, m, s in gauss]])

    x0 = np.array([float(p.value) for p in free])
    i = names.index("b1p")
    x0[i] = 1.8 * s8
    r = least_squares(residual, x0, x_scale=scale, diff_step=1e-3)
    err = np.sqrt(np.linalg.inv(r.jac.T @ r.jac)[i, i])
    chi2 = float(np.sum(residual(r.x)[:keep.sum()] ** 2))
    return r.x[i] / s8, err / s8, chi2, int(keep.sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spectrum", choices=sorted(CATALOGS),
                    help="measure this bin's spectrum and window from the catalogs, then stop")
    ap.add_argument("--fit", nargs="+", choices=TRACERS, default=list(TRACERS))
    ap.add_argument("--own", action="store_true", help="fit our own spectrum, not DESI's")
    ap.add_argument("--kmax", type=float, default=KMAX)
    ap.add_argument("--install", action="store_true", help="write the vendored table")
    args = ap.parse_args()
    if args.spectrum:
        measure_spectrum(args.spectrum)
        return 0
    if args.install and (set(args.fit) != set(TRACERS) or args.own or args.kmax != KMAX):
        ap.error("--install writes the whole table with the default fit")
    import pandas as pd
    rows = []
    for t in args.fit:
        own = args.own or t in OWN
        b, e, chi2, n = fit_b1(t, own, args.kmax)
        rows.append(dict(tracer=t, b1=round(b, 3), b1_err=round(e, 3), z_ref=_z_ref(t),
                         spectrum="catalogs" if own else "DESI"))
        print(f"{t:10s} b1 = {b:.3f} +- {e:.3f}   chi2 {chi2:.1f} / {n} points   "
              f"({rows[-1]['spectrum']})", flush=True)
    new = pd.DataFrame(rows)
    if args.install:
        path = (Path(__file__).resolve().parents[1] / "src" / "tracer_forecast_emulator"
                / "data" / "dr1" / "clustering_amplitude.csv")
        new.to_csv(path, index=False)
        print(f"wrote {path}")
        return 0
    old = pd.read_csv(reference_table_path("dr1", "clustering_amplitude.csv"), comment="#")
    both = new.merge(old, on="tracer", suffixes=("", "_table"))
    print("difference from the table:",
          dict(zip(both["tracer"], (both["b1"] - both["b1_table"]).round(3))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
