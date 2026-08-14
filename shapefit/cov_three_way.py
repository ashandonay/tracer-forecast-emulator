"""Data covariance three ways: ours (unwindowed), ours+window (thecov), DESI.

`--check cov` has always printed a large caveat that its ratios are not
interpretable (§56): our analytic covariance is UNWINDOWED and nearly diagonal
(off/diag ~ 0.005) while DESI's is the covariance of a window-convolved
estimator (nearest-neighbour ~ 0.6), so dividing them element-wise divides two
different objects. §108 measured what the window is worth -- 1.8x to 3.9x on the
diagonal, monotonic in n̄P₀ -- using thecov's survey kernels.

Adding that third series is what makes the comparison like-for-like, because
thecov's covariance is window-convolved in the same sense DESI's is. This is the
first plot in the shapefit family where an ours-vs-DESI ratio means something.

All three sit on the identical grid: k = 0.0225..0.1975 in 36 bins, ells (0, 2),
72x72. The kernels are only valid on the grid they were built for, so the script
asserts rather than interpolates.

The theory going into the windowed covariance comes from
`window_factor_per_tracer._multipoles_and_slices`, which rebuilds the pipeline's
REPT prediction (§107 measured it as reproducing production to 0.4% after the
Kaiser mismatch was fixed). Our own covariance carries its own P internally, so
the two are not bit-identical -- a ~0.4% effect, well below the factors here.

Usage (from shapefit/, emulator env):
    python cov_three_way.py
    python cov_three_way.py --tracers LRG2 QSO --matrix-tracer QSO
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "bao"))
warnings.filterwarnings("ignore")

_ELLS = (0, 2)


def _corr(C):
    d = np.sqrt(np.clip(np.diag(C), 1e-300, None))
    return C / np.outer(d, d)


def _offdiag(C):
    R = _corr(C)
    return float(np.mean(np.abs(R[~np.eye(R.shape[0], dtype=bool)])))


def _nn_corr(C, nk):
    """Mean nearest-neighbour correlation WITHIN each ell block -- the number
    that separates a windowed covariance from an unwindowed one."""
    R = _corr(C)
    vals = []
    for b in range(len(_ELLS)):
        s = b * nk
        vals += [R[s + i, s + i + 1] for i in range(nk - 1)]
    return float(np.mean(vals))


def _gather(tracer, rotated, thetacut, theory):
    import compare_to_desi as ctd
    import window_factor_per_tracer as wf

    ours = ctd.our_forecast(tracer, theory=theory)
    k = ours["k"]
    grid = np.arange(*[wf._KLIM[0] + wf._KLIM[2] / 2, wf._KLIM[1], wf._KLIM[2]])
    if k.size != grid.size or not np.allclose(k, grid):
        raise SystemExit(
            f"{tracer}: forecast grid {k.size} bins ({k[0]:.4f}..{k[-1]:.4f}) "
            f"does not match the kernel grid {grid.size} bins "
            f"({grid[0]:.4f}..{grid[-1]:.4f}). The kernels are only valid on "
            f"the grid they were built for; recompute rather than interpolate.")

    path = ctd._cov_path(tracer, rotated, thetacut)
    if path is None:
        return None
    C_desi = ctd.read_desi_cov(path, ours["k_edges"])

    P_ells, _, cosmo = wf._multipoles_and_slices(tracer, k)
    geom = wf._geometry(tracer, "1.0", cosmo)
    # §110: kernels built with the fit's own kmin have a corrupted first bin.
    # `_geometry` already warns; the reminder here is that THIS script's first-bin
    # numbers are the ones §109 quoted, and they move by ~1.9x once fixed.
    C_win = wf._thecov_cov(geom, P_ells)
    return {"k": k, "ours": ours["cov"], "win": C_win, "desi": C_desi,
            "kernel_kmin": getattr(geom, "kmin", None)}


def _plot_diag(res, label, tag):
    import matplotlib.pyplot as plt
    from util import plots_dir

    n = len(res)
    fig, axes = plt.subplots(2, n, figsize=(3.7 * n, 6.6), squeeze=False)
    style = {"ours": ("-", "C0", "ours (no window)"),
             "win": ("-", "C2", "ours + thecov window"),
             "desi": ("--", "k", "DESI")}
    for i, (tracer, r) in enumerate(res.items()):
        k, nk = r["k"], r["k"].size
        ax = axes[0][i]
        for key, (ls, c, lab) in style.items():
            ax.plot(k, np.sqrt(np.diag(r[key])[:nk]), ls, color=c, lw=1.5,
                    label=lab if i == 0 else None)
        ax.set_yscale("log")
        ax.set_title(tracer)
        ax.set_xlabel(r"$k$ [$h$/Mpc]")
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel(r"$\sigma(P_0)$")
            ax.legend(fontsize=8)

        ax = axes[1][i]
        ax.plot(k, (np.diag(r["ours"]) / np.diag(r["desi"]))[:nk], "-",
                color="C0", lw=1.5, label="ours / DESI" if i == 0 else None)
        ax.plot(k, (np.diag(r["win"]) / np.diag(r["desi"]))[:nk], "-",
                color="C2", lw=1.5, label="windowed / DESI" if i == 0 else None)
        ax.axhline(1.0, color="k", lw=0.8, ls=":")
        ax.set_yscale("log")
        ax.set_xlabel(r"$k$ [$h$/Mpc]")
        ax.grid(alpha=0.3)
        if i == 0:
            ax.set_ylabel(r"diag ratio to DESI, $\ell=0$")
            ax.legend(fontsize=8)
    fig.suptitle("ShapeFit data covariance: unwindowed vs windowed vs DESI DR1 "
                 f"({label})")
    fig.tight_layout()
    out = plots_dir() / f"shapefit_cov_three_way_diag_{label}{tag}.png"
    fig.savefig(out, dpi=140)
    print(f"  wrote {out}")


def _plot_matrix(r, tracer, label):
    import matplotlib.pyplot as plt
    from util import plots_dir

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for ax, key, ttl in zip(axes, ("ours", "win", "desi"),
                            ("ours (no window)", "ours + thecov window",
                             "DESI DR1")):
        im = ax.imshow(_corr(r[key]), cmap="seismic", vmin=-1, vmax=1,
                       origin="lower")
        nk = r["k"].size
        ax.axhline(nk - 0.5, color="k", lw=0.6)
        ax.axvline(nk - 0.5, color="k", lw=0.6)
        ax.set_title(f"{ttl}\nmean |corr| {_offdiag(r[key]):.3f}, "
                     f"nearest-nbr {_nn_corr(r[key], nk):+.3f}", fontsize=9)
        ax.set_xlabel(r"row ($\ell=0$ then $\ell=2$)")
    fig.colorbar(im, ax=axes, fraction=0.02, label="correlation")
    fig.suptitle(f"{tracer}: correlation matrix, three ways")
    out = plots_dir() / f"shapefit_cov_three_way_corr_{tracer}_{label}.png"
    fig.savefig(out, dpi=140)
    print(f"  wrote {out}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracers", nargs="+",
                   default=["BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO"])
    p.add_argument("--matrix-tracer", default="LRG2")
    p.add_argument("--rotated", action="store_true")
    p.add_argument("--thetacut", action="store_true")
    p.add_argument("--theory", default="rept")
    args = p.parse_args()

    import compare_to_desi as ctd
    from util import subset_tag

    label = ("rotated+thetacut" if args.rotated
             else ("thetacut" if args.thetacut else "plain")).replace("+", "_")

    res = {}
    print(f"{'tracer':>7s} {'ours/DESI':>10s} {'win/DESI':>9s} "
          f"{'|corr| ours':>12s} {'win':>7s} {'DESI':>7s} "
          f"{'nn ours':>8s} {'win':>7s} {'DESI':>7s}")
    for t in args.tracers:
        r = _gather(t, args.rotated, args.thetacut, args.theory)
        if r is None:
            print(f"{t:>7s}   no DESI covariance file")
            continue
        res[t] = r
        nk = r["k"].size
        ro = np.median((np.diag(r["ours"]) / np.diag(r["desi"]))[:nk])
        rw = np.median((np.diag(r["win"]) / np.diag(r["desi"]))[:nk])
        print(f"{t:>7s} {ro:>10.3f} {rw:>9.3f} "
              f"{_offdiag(r['ours']):>12.3f} {_offdiag(r['win']):>7.3f} "
              f"{_offdiag(r['desi']):>7.3f} "
              f"{_nn_corr(r['ours'], nk):>8.3f} {_nn_corr(r['win'], nk):>7.3f} "
              f"{_nn_corr(r['desi'], nk):>7.3f}", flush=True)

    if res:
        tag = subset_tag(list(res), ctd.TRACERS_ALL)
        _plot_diag(res, label, tag)
        mt = args.matrix_tracer if args.matrix_tracer in res else list(res)[0]
        _plot_matrix(res[mt], mt, label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
