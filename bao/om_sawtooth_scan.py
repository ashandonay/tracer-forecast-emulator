#!/usr/bin/env python
"""Fine Omega_m scan at fixed N and hrdrag, to resolve the Om-locked wiggle.

The training labels carry structure in Omega_m that is NOT sampling noise: a
split-half of `fourier/v1` reproduces LRG3_ELG1's rho residuals bin for bin
(correlation +0.93), and the binned medians are 2.3-2.8x rougher than their own
bootstrap floor in every target. The training sets cannot say what the structure
IS, because there N and hrdrag vary alongside Omega_m and each bin holds ~277
samples.

This holds N at DR1 and hrdrag at fiducial and sweeps Omega_m on a grid far finer
than the wiggle, so the shape is read directly rather than through a median.

What the shape distinguishes:

  * STEPS -- flat runs broken by discontinuous jumps at reproducible Omega_m --
    say integer-argmax box snapping, the mechanism already on record for a
    ~0.15% sawtooth that survived the Wallisch2018 de-wiggling fix.
  * a smooth oscillation says something physical: the BAO feature moving through
    fixed k bins as Omega_m changes the comoving distance.
  * noise on this grid would mean the training-set structure is an artefact of
    the (N, hrdrag) marginalisation and not of Omega_m at all.

Usage (from bao/, emulator env):
    python om_sawtooth_scan.py --tracer LRG3_ELG1 --workers 12
    python om_sawtooth_scan.py --tracer LRG3_ELG1 --plot-only
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

HRDRAG_FID = 99.08
_CTX = {}


_BAO = str(Path(__file__).resolve().parent)


def _pin_bao_path():
    """Force bao/ to the front and evict any same-named shapefit module.

    `bao/` and `shapefit/` both define `core`, `fourier_space` and
    `windowed_cov` as TOP-LEVEL module names, so which one an `import` resolves
    to is a property of sys.path order rather than of this file. In a spawn
    worker that order is inherited from the parent and is not reliably bao's:
    the first run of this scan loaded shapefit's `fourier_space`, whose
    `run_fisher` takes no `kmax_cov`, and every one of the 141 points died with
    a TypeError in 3 seconds. Pinning the path here makes the worker's imports
    independent of how it was started.
    """
    while _BAO in sys.path:
        sys.path.remove(_BAO)
    sys.path.insert(0, _BAO)
    import sys as _s
    for name in ("core", "fourier_space", "windowed_cov", "util"):
        mod = _s.modules.get(name)
        if mod is not None and name != "util" and not str(
                getattr(mod, "__file__", "")).startswith(_BAO):
            del _s.modules[name]


def _init(tracer, kmax):
    """One wmatrix per worker. Building it is the expensive part and it does not
    depend on Omega_m -- the kernel geometry is frozen at fiducial, which is
    exactly the production configuration this scan is probing."""
    _pin_bao_path()
    import core
    import windowed_cov as wc
    apmode = "qiso" if core.is_iso_tracer_bin(tracer, "dr1") else "qparqper"
    _CTX["wm"] = wc.bao_fit_wmatrix(tracer, kmax=kmax, apmode=apmode)
    _CTX["tracer"] = tracer
    _CTX["kmax"] = kmax


def _one(om):
    _pin_bao_path()
    import core
    import fourier_space as fs
    assert fs.__file__.startswith(_BAO), fs.__file__
    from util import get_tracer_config, tracer_area, dr1_ntracers
    t = _CTX["tracer"]
    cfg = get_tracer_config(t, data_release="dr1")
    sample = {**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY,
              "Om": float(om), "hrdrag": HRDRAG_FID,
              "N_tracers": float(dr1_ntracers(t))}
    try:
        tg = fs.run_fisher(sample, tracer_bin=t, zrange=cfg["zrange"],
                           z_eff=float(cfg["z_eff"]),
                           area=tracer_area(t, "dr1"),
                           windowed_cov=True, wmatrix=_CTX["wm"],
                           kmax_cov=_CTX["kmax"])
        trip = np.asarray(fs._cov_to_sigma_triplet(tg))
        # `run_fisher` returns covariance elements, not rho -- same formula
        # `frozen_kernel_check._rho` uses.
        den = (tg["cov_DH_over_rd_DH_over_rd"]
               * tg["cov_DM_over_rd_DM_over_rd"])
        rho = (float(tg["cov_DH_over_rd_DM_over_rd"] / np.sqrt(den))
               if den > 0 else np.nan)
        return float(om), float(trip[0]), float(trip[1]), float(trip[2]), rho
    except Exception as exc:
        print(f"\n  Om={om:.4f} FAILED: {type(exc).__name__}: "
              f"{str(exc).splitlines()[0][:80]}")
        return float(om), np.nan, np.nan, np.nan, np.nan


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracer", default="LRG3_ELG1")
    ap.add_argument("--om-min", type=float, default=0.10)
    ap.add_argument("--om-max", type=float, default=0.45)
    ap.add_argument("--step", type=float, default=0.0025,
                    help="far finer than the ~0.05 scale of the wiggle")
    ap.add_argument("--kmax", type=float, default=0.30)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()

    from util import plots_dir
    cache = Path(__file__).resolve().parent / f"om_scan_{a.tracer}.npz"

    if not a.plot_only:
        oms = np.arange(a.om_min, a.om_max + 0.5 * a.step, a.step)
        print(f"{a.tracer}: {len(oms)} points, Om {oms[0]:.4f}..{oms[-1]:.4f} "
              f"step {a.step}, {a.workers} workers")
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        t0 = time.perf_counter()
        rows = []
        with ctx.Pool(a.workers, initializer=_init,
                      initargs=(a.tracer, a.kmax)) as pool:
            for i, r in enumerate(pool.imap(_one, oms), 1):
                rows.append(r)
                if i % 10 == 0:
                    el = time.perf_counter() - t0
                    print(f"\r  {i}/{len(oms)}  {el:.0f}s  "
                          f"ETA {el / i * (len(oms) - i):.0f}s", end="",
                          flush=True)
        r = np.array(rows)
        np.savez(cache, om=r[:, 0], sigma_DH=r[:, 1], sigma_DM=r[:, 2],
                 sigma_DV=r[:, 3], rho=r[:, 4])
        print(f"\nwrote {cache}  ({time.perf_counter() - t0:.0f}s)")

    d = np.load(cache)
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    om = d["om"]
    for ax, key, lab in ((axes[0], "sigma_DH", "$\\sigma(D_H/r_d)$"),
                         (axes[1], "sigma_DM", "$\\sigma(D_M/r_d)$"),
                         (axes[2], "rho", "$\\rho(D_H, D_M)$")):
        v = d[key]
        ok = np.isfinite(v)
        ax.plot(om[ok], v[ok], "-", lw=1.0, color="tab:blue")
        ax.plot(om[ok], v[ok], ".", ms=3, color="tab:blue")
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        # A smooth quintic through the trend; the residual is the wiggle, and
        # its SHAPE is the whole point -- steps mean snapping, a wave means the
        # BAO feature moving through the k bins.
        if ok.sum() > 8:
            c = np.polyfit(om[ok], v[ok], 5)
            ax2 = ax.twinx()
            ax2.plot(om[ok], v[ok] - np.polyval(c, om[ok]), "-", lw=1.0,
                     color="tab:red", alpha=0.75)
            ax2.set_ylabel("residual", color="tab:red", fontsize=9)
            ax2.tick_params(axis="y", labelcolor="tab:red", labelsize=8)
    axes[-1].set_xlabel("$\\Omega_m$")
    fig.suptitle(f"{om.size}-point $\\Omega_m$ scan"
                 f"  --  N = DR1 and hrdrag = fiducial held fixed\n"
                 "blue = label (left axis), red = residual to a smooth quintic "
                 "(right axis)", fontsize=12)
    fig.tight_layout()
    out = plots_dir() / f"bao_om_scan_{Path(cache).stem.split('_', 2)[-1]}.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
