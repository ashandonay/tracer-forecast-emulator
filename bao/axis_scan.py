#!/usr/bin/env python
"""Fine 1-D scans of the BAO targets along each emulator INPUT axis.

The emulator learns sigma(DH/rd), sigma(DM/rd) and rho from three inputs --
`N_tracers`, `Omega_m`, `hrdrag`. The training sets cannot show what any one
axis does on its own: all three vary together, and a binned median over ~277
samples per bin blurs exactly the structure that decides how hard the fit is.
This holds two axes fixed and sweeps the third on a grid far finer than any
feature, so the SHAPE is read directly rather than through a median.

Was `om_sawtooth_scan.py`, which did this for Omega_m alone. What that found is
the reason the tool is worth generalising:

  * STEPS -- flat runs broken by discontinuous jumps at reproducible values --
    say integer-argmax box snapping, the mechanism already on record for a
    ~0.15% sawtooth that survived the Wallisch2018 de-wiggling fix. A step is
    NOT smooth in any basis and no amount of network capacity fits it; it has to
    be fixed upstream or accepted as a noise floor.
  * a smooth oscillation says something physical -- the BAO feature moving
    through fixed k bins as the comoving distance changes.
  * a clean power law says the axis is nearly free. MEASURED (S120): `hrdrag`
    is EXACTLY a scale. All six tracers on the Fourier path and LRG2/LRG3_ELG1/
    QSO on the config path return slope -1.0000 over the full two-decade prior,
    with sigma*hrdrag constant to 2.2e-14 % and rho's spread 0.00 (config) /
    1.1e-16 (Fourier). It is structural, not numerical: hrdrag enters
    `_to_bao_cosmo_params` as a pure scale on D/r_d, so it sets the VALUE of the
    target and never its relative precision. Anything other than -1.0000 there
    is a bug, not a feature to learn.

    CONSEQUENCE FOR THE EMULATOR: this is not a real input dimension. Train on
    `sigma * hrdrag / hrdrag_fid` (equivalently the relative error) and the axis
    drops out EXACTLY; rho needs only (N_tracers, Omega_m). A design that
    samples it uniformly spends a third of its dimensionality on a closed form.

The measured log-log slope is printed for every axis, which is the cheapest
statement of how much of each axis is trivial.

Usage (from bao/, emulator env):
    python axis_scan.py --tracer LRG2 --axis Om --workers 12
    python axis_scan.py --tracer LRG2 --axis hrdrag
    python axis_scan.py --tracer LRG2 --axis N_tracers
    python axis_scan.py --tracer LRG2 --axis Om --plot-only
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

# Per axis: (label, log-spaced grid?, default range).
# Om starts at 0.055 and not at the training floor: omega_cdm goes NEGATIVE
# below Om ~ 0.0507, so the bottom of the prior is unphysical rather than
# merely extreme, and a scan through it would be scanning a crash.
AXES = {
    "Om":        dict(label="$\\Omega_m$", log=False, lo=0.055, hi=0.99,
                      n=190),
    "hrdrag":    dict(label="$h r_{\\rm drag}$  [Mpc]", log=True, lo=10.5,
                      hi=1000.0, n=150),
    "N_tracers": dict(label="$N_{\\rm tracers}\\;/\\;N_{\\rm DR1}$", log=False,
                      lo=None, hi=None, n=150),   # per-tracer, from the box
}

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


def _init(tracer, kmax, axis):
    """One wmatrix per worker. Building it is the expensive part and it does not
    depend on ANY of the three axes -- the kernel geometry is frozen at the
    fiducial cosmology and DR1 density, which is exactly the production
    configuration this scan is probing."""
    _pin_bao_path()
    from tracer_forecast_emulator.bao import core
    from tracer_forecast_emulator.bao import windowed_cov as wc
    apmode = "qiso" if core.is_iso_tracer_bin(tracer, "dr1") else "qparqper"
    _CTX["wm"] = wc.bao_fit_wmatrix(tracer, kmax=kmax, apmode=apmode)
    _CTX.update(tracer=tracer, kmax=kmax, axis=axis, apmode=apmode)


def _one(value):
    _pin_bao_path()
    from tracer_forecast_emulator.bao import core
    from tracer_forecast_emulator.bao import fourier_space as fs
    assert fs.__file__.startswith(_BAO), fs.__file__
    from util import get_tracer_config, tracer_area, dr1_ntracers
    t, axis = _CTX["tracer"], _CTX["axis"]
    cfg = get_tracer_config(t, data_release="dr1")
    # Two axes pinned at the reference point, the third swept. `N_tracers` is
    # swept as a FACTOR of DR1 so one grid means the same thing for every
    # tracer; the sample wants the absolute count.
    sample = {**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY,
              "Om": float(core.FID_COSMOLOGY["Om"]), "hrdrag": HRDRAG_FID,
              "N_tracers": float(dr1_ntracers(t))}
    if axis == "N_tracers":
        sample["N_tracers"] = float(dr1_ntracers(t)) * float(value)
    else:
        sample[axis] = float(value)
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
        return float(value), float(trip[0]), float(trip[1]), float(trip[2]), rho
    except Exception as exc:
        print(f"\n  {axis}={value:.4g} FAILED: {type(exc).__name__}: "
              f"{str(exc).splitlines()[0][:80]}")
        return float(value), np.nan, np.nan, np.nan, np.nan


def _grid(axis, tracer, lo, hi, npt):
    spec = AXES[axis]
    if axis == "N_tracers" and (lo is None or hi is None):
        lo, hi = _box_from_training(tracer)
    lo = spec["lo"] if lo is None else lo
    hi = spec["hi"] if hi is None else hi
    if spec["log"]:
        return np.geomspace(lo, hi, npt)
    return np.linspace(lo, hi, npt)


def _box_from_training(tracer, version="fourier/v1"):
    """The n_factor box this tracer was actually TRAINED on.

    Hardcoding one range would be wrong: the design boxes are per-tracer (BGS
    0.45-1.60, QSO 0.28-1.25, LRG2 0.35-1.50), so a shared grid would scan
    outside the prior for some tracers and inside it for others. Falls back to
    a conservative window if the set is not on this machine.
    """
    from util import dr1_ntracers, get_default_save_path
    quantity, ver = version.split("/", 1)
    # Built through the util helper, never by hand: the layout is
    # {analysis}/training_data/{release}/{cosmo_model}/{quantity}/v{N} and the
    # analysis segment has to stay above the quantity, because `covar` is a
    # valid quantity for bao AND shapefit.
    root = Path(get_default_save_path(analysis="bao", quantity=quantity,
                                      cosmo_model="base",
                                      data_release="dr1")) / ver
    f = root / f"{tracer}_train.npz"
    if not f.exists():
        print(f"  no training set at {f} -- falling back to [0.5, 1.5]")
        return 0.5, 1.5
    x = np.load(f)["x"]
    N0 = dr1_ntracers(tracer)
    return float(x[:, 0].min() / N0), float(x[:, 0].max() / N0)


def _slope(x, y, xlog):
    """d log y / d log x over the whole scan, NaN-safe. For `hrdrag` this is the
    one number that says whether S103's exact 1/hrdrag law is still in force."""
    m = np.isfinite(y) & (y > 0) & (x > 0)
    if m.sum() < 8:
        return np.nan
    return float(np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0])


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracer", default="LRG2")
    ap.add_argument("--axis", choices=list(AXES), default="Om")
    ap.add_argument("--lo", type=float, default=None,
                    help="default: the axis range, or for N_tracers this "
                         "tracer's own training box")
    ap.add_argument("--hi", type=float, default=None)
    ap.add_argument("--num", type=int, default=None)
    from tracer_forecast_emulator.bao import core
    ap.add_argument("--kmax", type=float, default=core.LABEL_KMAX_COV)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()

    from util import plots_dir
    spec = AXES[a.axis]
    npt = a.num or spec["n"]
    cache = (Path(__file__).resolve().parent
             / f"axis_scan_{a.tracer}_{a.axis}.npz")

    if not a.plot_only:
        vals = _grid(a.axis, a.tracer, a.lo, a.hi, npt)
        print(f"{a.tracer}: {a.axis} scan, {len(vals)} points "
              f"{vals[0]:.4g}..{vals[-1]:.4g}"
              f"{' (log)' if spec['log'] else ''}, {a.workers} workers")
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        t0 = time.perf_counter()
        rows = []
        with ctx.Pool(a.workers, initializer=_init,
                      initargs=(a.tracer, a.kmax, a.axis)) as pool:
            for i, r in enumerate(pool.imap(_one, vals), 1):
                rows.append(r)
                if i % 10 == 0:
                    el = time.perf_counter() - t0
                    print(f"\r  {i}/{len(vals)}  {el:.0f}s  "
                          f"ETA {el / i * (len(vals) - i):.0f}s", end="",
                          flush=True)
        r = np.array(rows)
        np.savez(cache, x=r[:, 0], sigma_DH=r[:, 1], sigma_DM=r[:, 2],
                 sigma_DV=r[:, 3], rho=r[:, 4], axis=a.axis, tracer=a.tracer)
        print(f"\nwrote {cache}  ({time.perf_counter() - t0:.0f}s)")

    d = np.load(cache, allow_pickle=True)
    from tracer_forecast_emulator.bao import core
    import matplotlib.pyplot as plt
    x = d["x"]
    iso = bool(core.is_iso_tracer_bin(a.tracer, "dr1"))
    # A qiso bin is rank-1 in (DH, DM): one dilation scales both, so its DH, DM
    # and rho are degenerate rather than measured. Plotting them would invent
    # three curves out of one degree of freedom -- same rule as `_channels`.
    panels = ([("sigma_DV", "$\\sigma(D_V/r_d)$", False)] if iso else
              [("sigma_DH", "$\\sigma(D_H/r_d)$", False),
               ("sigma_DM", "$\\sigma(D_M/r_d)$", False),
               ("rho", "$\\rho(D_H, D_M)$", True)])

    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3.4 * len(panels)),
                             sharex=True, squeeze=False)
    axes = axes[:, 0]
    slopes = []
    for ax, (key, lab, is_rho) in zip(axes, panels):
        v = d[key]
        ok = np.isfinite(v)
        # ONE series. The markers are the same array as the line -- they say
        # where the grid points are, which is worth showing only when the grid
        # is coarse enough to see. At 150+ points they merge into the line and
        # the panel reads as two datasets, which it never was.
        ax.plot(x[ok], v[ok], "-", lw=1.2, color="tab:blue",
                marker="." if ok.sum() <= 60 else None, ms=4)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
        if spec["log"]:
            ax.set_xscale("log")
        if not is_rho:
            ax.set_yscale("log")
            sl = _slope(x, v, spec["log"])
            slopes.append((lab, sl))
        # The residual to a smooth trend is the whole point: a STEP means box
        # snapping, a wave means something physical, noise means the axis
        # carries no structure at this resolution. Fitted in the plotted
        # variable so the residual is fractional for sigma and absolute for rho.
        if ok.sum() > 8:
            u = np.log(x[ok]) if spec["log"] else x[ok]
            w = np.log(v[ok]) if not is_rho else v[ok]
            fit = np.polyval(np.polyfit(u, w, 5), u)
            res = (100.0 * (np.exp(w - fit) - 1.0)) if not is_rho else (w - fit)
            ax2 = ax.twinx()
            ax2.plot(x[ok], res, "-", lw=1.0, color="tab:red", alpha=0.75)
            ax2.set_ylabel("residual [%]" if not is_rho else "residual",
                           color="tab:red", fontsize=9)
            ax2.tick_params(axis="y", labelcolor="tab:red", labelsize=8)
    axes[-1].set_xlabel(spec["label"])

    ref = {"Om": float(core.FID_COSMOLOGY["Om"]), "hrdrag": HRDRAG_FID,
           "N_tracers": 1.0}
    held = ", ".join(f"{k} = {ref[k]:g}" for k in AXES if k != a.axis)
    sl_txt = "   ".join(f"d log {l} / d log x = {s:+.3f}" for l, s in slopes)
    fig.suptitle(
        f"{a.tracer} — {x.size}-point {a.axis} scan, {held} held fixed\n"
        f"blue = target (left axis), red = residual to a smooth quintic "
        f"(right axis)\n{sl_txt}", fontsize=11)
    fig.tight_layout()
    out = plots_dir() / f"bao_axis_scan_{a.tracer}_{a.axis}.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    for l, s in slopes:
        print(f"    d log {l} / d log {a.axis} = {s:+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
