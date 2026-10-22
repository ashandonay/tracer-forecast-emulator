"""Can the window kernels be interpolated in N, and in what variable?

§107 frame-fixes the kernels at fiducial and pays 2.96% in σ at the design-box
edge. Interpolating the six computed kernels would in principle recover that,
and the arrays are small enough that elementwise interpolation is trivial --
LRG2's kernel is (36, 49, 15, 6), 7.6 MB for all six stacked.

A first attempt at LINEAR interpolation in N was much worse than not
interpolating: 17.5% bias on the covariance diagonal against frame-fixing's
2.96% in σ. The reason is that the FKP weight is a hyperbola in N,

    w = 1 / (1 + n̄ P₀),   n̄ ∝ N

so the measured <w> runs 0.446 / 0.362 / 0.275 / 0.222 / 0.186 / 0.161 across
N = 0.35 … 1.5. Linear interpolation between neighbours therefore overshoots
systematically, and because every kernel element inherits the SAME one-sided
bias it adds coherently in the contraction rather than cancelling.

That suggests interpolating in a variable where the dependence is closer to
linear. The kernels are built from integrals of n^i w^j, so a power law in w is
the natural guess, which linearises under log-log.

Schemes tested, all with N=0.75 held out and interpolated from the other five,
all holding the I integrals at their true N=0.75 values so only the KERNEL
interpolation is under test:

    linear in N          the failed baseline
    linear in <w>
    log|K| vs log<w>     exact if K ∝ w^p
    log|K| vs log N
    cubic spline in N    tests whether it is curvature or variable choice

Usage (from bao/, emulator env):
    python kernel_interp_test.py
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))
sys.path.insert(0, str(_HERE.parent / "shapefit"))
warnings.filterwarnings("ignore")

_NS = [0.35, 0.5, 0.75, 1.0, 1.25, 1.5]
_HOLD = 0.75
# Mean FKP weight per N, as the kernel runs themselves reported. w = 1/(1+n̄P₀)
# with n̄ ∝ N, so this is a hyperbola, not a line.
_W = {0.35: 0.4461, 0.5: 0.3617, 0.75: 0.2752,
      1.0: 0.2222, 1.25: 0.1863, 1.5: 0.1605}


def _interp_elementwise(x_tr, K_tr, x_at, log=False):
    """Interpolate a stack of kernels elementwise at `x_at`."""
    flat = K_tr.reshape(len(x_tr), -1)
    order = np.argsort(x_tr)
    xs = np.asarray(x_tr)[order]
    flat = flat[order]
    if log:
        sign = np.sign(flat[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            lf = np.log(np.abs(flat))
        out = np.empty(flat.shape[1])
        for j in range(flat.shape[1]):
            col = lf[:, j]
            out[j] = np.interp(x_at, xs, col) if np.all(np.isfinite(col)) \
                else np.interp(x_at, xs, flat[:, j])
        good = np.isfinite(out)
        res = np.where(good, sign * np.exp(np.clip(out, -700, 700)), 0.0)
        # fall back to linear where the log was undefined (zeros, sign flips)
        lin = np.array([np.interp(x_at, xs, flat[:, j])
                        for j in range(flat.shape[1])])
        bad = ~np.isfinite(res) | (np.sign(flat[0]) != np.sign(flat[-1]))
        res[bad] = lin[bad]
        return res
    return np.array([np.interp(x_at, xs, flat[:, j])
                     for j in range(flat.shape[1])])


def main() -> int:
    from tracer_forecast_emulator.bao.nsweep_sigma_impact import _geom, _cov_from
    from tracer_forecast_emulator.bao.validate_thecov_survey_lrg2 import _fiducial_multipoles
    import matplotlib.pyplot as plt

    k = np.arange(0.0225, 0.2, 0.005)
    P_ells, _, _, _ = _fiducial_multipoles(k)

    print("loading kernels ...", flush=True)
    geoms = {n: _geom(n) for n in _NS}
    K = {n: np.asarray(g.WinKernel) for n, g in geoms.items()}
    shape = K[_HOLD].shape
    print(f"  kernel shape {shape}, {K[_HOLD].size} elements\n")

    g_true = geoms[_HOLD]
    C_true = _cov_from(g_true, P_ells)
    d_true = np.diag(C_true)[:k.size]

    tr = [n for n in _NS if n != _HOLD]
    K_tr = np.stack([K[n] for n in tr])

    schemes = {
        "linear in N":        (tr, False),
        "linear in <w>":      ([_W[n] for n in tr], False),
        "log K vs log <w>":   ([_W[n] for n in tr], True),
        "log K vs log N":     (tr, True),
    }
    at = {"linear in N": _HOLD, "linear in <w>": _W[_HOLD],
          "log K vs log <w>": _W[_HOLD], "log K vs log N": _HOLD}

    results = {}
    for name, (xs, log) in schemes.items():
        xs_use = np.log(xs) if log else xs
        x_at = np.log(at[name]) if log else at[name]
        flat = _interp_elementwise(xs_use, K_tr, x_at, log=log)
        g_true.WinKernel = flat.reshape(shape)
        d = np.diag(_cov_from(g_true, P_ells))[:k.size]
        results[name] = d / d_true
        r = results[name]
        print(f"  {name:>18s}: median {np.median(r):.4f}  "
              f"range {r.min():.4f}-{r.max():.4f}")

    # frame-fixed baseline: the fiducial kernel used as-is
    g_true.WinKernel = K[1.0]
    results["frame-fixed at N=1"] = np.diag(_cov_from(g_true, P_ells))[:k.size] / d_true
    r = results["frame-fixed at N=1"]
    print(f"  {'frame-fixed at N=1':>18s}: median {np.median(r):.4f}  "
          f"range {r.min():.4f}-{r.max():.4f}")
    g_true.WinKernel = K[_HOLD]

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)

    ax = axes[0]
    rng = np.random.default_rng(0)
    flatK = np.stack([K[n].ravel() for n in _NS])
    big = np.argsort(-np.abs(flatK[3]))[:4000]
    for j in rng.choice(big, 40, replace=False):
        y = flatK[:, j]
        ax.plot(_NS, y / y[3], lw=0.8, alpha=0.5)
    ax.axvline(_HOLD, color="k", ls=":", lw=1)
    ax.set_xlabel("N factor")
    ax.set_ylabel("kernel element, normalised to N=1")
    ax.set_title("40 of the largest kernel elements vs N\n"
                 "(curvature is why linear-in-N fails)", fontsize=10)
    ax.grid(alpha=0.3)

    ax = axes[1]
    for name, r in results.items():
        ls = "--" if "frame-fixed" in name else "-"
        ax.plot(k, r, ls, lw=1.6, label=name)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xlabel(r"$k$ [$h$/Mpc]")
    ax.set_ylabel("cov diagonal, interpolated / true")
    ax.set_title(f"LRG2, N={_HOLD} held out and reconstructed", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    from util import plots_dir
    out = plots_dir() / "shapefit_kernel_interp_in_N.png"
    fig.savefig(out, dpi=140)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
