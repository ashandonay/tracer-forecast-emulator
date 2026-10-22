"""Diagnostic report for the ShapeFit MCMC chains.

`mcmc.py` prints a summary table and writes a JSON, but every convergence
question in S116-S118 was answered by ad-hoc scripts against the saved chains --
the same four diagnostics recomputed by hand each time. This is those four, as
a reusable entry point, so a future run is judged the same way without
rewriting them.

    python mcmc_report.py --run-dir <dir>                    # all tracers, marg
    python mcmc_report.py --run-dir <dir> --config plain
    python mcmc_report.py --run-dir <dir> --tracers LRG2     # cheap smoke test

Writes `shapefit_mcmc_<config>_<tracer>.png` per tracer plus one
`shapefit_mcmc_<config>_summary.png`, into `plots/`.

WHAT EACH PANEL IS FOR, AND WHY
-------------------------------
The 50-tau criterion is unreachable on this posterior (S118: with tau ~ n/12 the
test `n > 50 tau` reads `n > 4.2 n`), so these chains have to be judged the way
the BAO ones are -- `bao/mcmc.py` has no convergence check at all and rests on
seed-sweep stability. That makes the panels below the standard, not a
supplement to a criterion that fires.

  trace        Stationarity by eye. A walker ensemble still migrating shows a
               visible ramp; one confined to a sub-region shows suspicious
               flatness. Cheap, and it catches gross failures the summary
               statistics smooth over -- S116's walker-start bug was 40 sigma
               from the peak and would have been obvious here.

  acf          Whether tau is REAL or an artifact of a short chain. S117 found
               n/tau pinned near 12 across every configuration tried, which
               looked like an estimator artifact until the ACF showed 0.3-0.4
               correlation still at lag 80. Plotted per parameter because a
               single slow mode shared by all of them means one stiff
               degeneracy rather than many separate problems -- which is what
               these chains show.

  tau growth   The diagnostic that matters. A converged chain has tau plateau,
               so n/tau climbs linearly and crosses 50. A chain whose tau
               tracks n has n/tau pinned and never crosses. The 50-tau line is
               drawn so the gap is visible rather than inferred.

  sigma vs n   DISJOINT quarters, not cumulative windows. Cumulative windows
               share most of their samples with each other, so they damp
               exactly the slow drift worth detecting; a first pass at this in
               S118 used them and had to be redone. The per-quarter noise floor
               1/sqrt(2 N_eff/4) is drawn as a band -- scatter inside it is
               sampling noise, excursions outside it are drift.

  N_eff        `nwalkers * n / tau`, and the reason chain length stopped
               helping: with n/tau pinned this is INDEPENDENT of n, so more
               iterations add correlated rows and no information. Only walkers
               and seeds raise it.

  vs Fisher    The result. The estimator check S115 called for: MCMC sigma over
               Fisher sigma per target, which is the projection-effect uplift.

SEEDS
-----
With more than one seed the traces overlay and the summary grows a scatter
column. That column is the only check no within-chain diagnostic can replace:
a chain confined to a sub-region is perfectly stationary from the inside, and
only an independent starting draw can find it. A single-seed run leaves it
blank, and S118's run did.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore")

from tracer_forecast_emulator.shapefit import mcmc as mc
from tracer_forecast_emulator.shapefit import fourier_space as fs
from util import plots_dir, subset_tag

_TRACERS = ["BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO"]
_KEYS = ["sigma_qiso", "sigma_qap", "sigma_f_sigmar_frac", "sigma_m"]
_LBL = [r"$q_{\rm iso}$", r"$q_{\rm ap}$", r"$f\sigma_r/f\sigma_r$", r"$m$"]
_NWALKERS_DEFAULT = 32


# ---------------------------------------------------------------------------
def _load_chains(run_dir: Path, config: str, tracer: str):
    """[(seed, chain (niter, nwalkers, ndim), names)], newest naming only.

    `mcmc.py` saves the chain ALREADY FLATTENED and post-burn, so the walker
    axis has to be restored before any per-walker diagnostic. nwalkers comes
    from the JSON when it is there rather than being assumed.
    """
    import json
    nw = _NWALKERS_DEFAULT
    jf = run_dir / f"mcmc_{config}_{tracer}.json"
    if jf.exists():
        try:
            diag = json.loads(jf.read_text())[tracer]["diag"]
            nw = int(next(iter(diag.values()))["nwalkers"])
        except Exception:
            pass
    out = []
    for f in sorted(run_dir.glob(f"chain_{config}_{tracer}_seed*.npy.npz")):
        if "_partial" in f.name:
            continue
        m = re.search(r"seed(\d+)", f.name)
        d = np.load(f, allow_pickle=True)
        ch = np.asarray(d["chain"], dtype=np.float64)
        if ch.ndim == 2:
            ch = ch.reshape(-1, nw, ch.shape[-1])
        out.append((int(m.group(1)) if m else -1, ch,
                    [str(x) for x in d["names"]]))
    return out


def _acf(x, nlag):
    """Normalised ACF of an ensemble, x = (niter, nwalkers), averaged over
    walkers. FFT rather than a loop: at 3000 x 32 the direct form is slow
    enough to discourage running the diagnostic at all."""
    y = x - x.mean()
    n = len(y)
    f = np.fft.fft(y, n=2 * n, axis=0)
    a = np.fft.ifft(f * np.conjugate(f), axis=0)[:n].real
    a = a.mean(axis=1)
    return (a / a[0])[:nlag]


def _tau(x):
    import emcee
    return float(emcee.autocorr.integrated_time(x, tol=0)[0])


def _sigmas(ch, names, info, fsr, lo, hi):
    flat = ch[lo:hi].reshape(-1, ch.shape[2])
    return mc.summarize(mc.compress(flat, names, info), fsr)


# ---------------------------------------------------------------------------
def plot_tracer(run_dir, config, tracer, out_path, cov_name="windowed"):
    chains = _load_chains(run_dir, config, tracer)
    if not chains:
        print(f"  {tracer}: no chains in {run_dir}")
        return None
    names = chains[0][2]
    ndim = chains[0][1].shape[2]

    # The Fisher reference must use the SAME covariance the chain was run on,
    # or the uplift panel compares two different likelihoods.
    cov_f = run_dir.parent / f"cov_{tracer}_{cov_name}.npz"
    cov = np.load(cov_f)["cov"] if cov_f.exists() else None
    info = mc.build(tracer, "rept", cov_override=cov,
                    marg_linear=(config == "marg"))
    fsr = float(info["f_sigmar_fid"])
    sfd = np.sqrt(np.diag(fs._sf_fisher_reduction(info)))
    fisher = {f"sigma_{p}": sfd[i] for i, p in enumerate(mc._PARAMS)}
    fisher["sigma_f_sigmar_frac"] = sfd[2] / fsr

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.4))
    colors = plt.cm.viridis(np.linspace(0.1, 0.8, max(len(chains), 2)))

    # --- 1. traces of the sampled compressed parameters ---------------------
    ax = axes[0][0]
    idx = [names.index(p) for p in ("qiso", "qap") if p in names]
    for (seed, ch, _), c in zip(chains, colors):
        for j, i in enumerate(idx):
            ax.plot(ch[:, ::4, i].mean(axis=1), lw=0.8, color=c,
                    ls="-" if j == 0 else "--",
                    label=f"seed {seed}" if j == 0 else None)
    ax.set_xlabel("iteration (post-burn)"); ax.set_ylabel("ensemble mean")
    ax.set_title("trace: $q_{\\rm iso}$ (solid), $q_{\\rm ap}$ (dashed)", fontsize=10)
    if len(chains) > 1:
        ax.legend(fontsize=7)

    # --- 2. ACF -------------------------------------------------------------
    ax = axes[0][1]
    seed, ch, _ = chains[0]
    nlag = min(200, ch.shape[0] // 2)
    for i, nm in enumerate(names):
        ax.plot(_acf(ch[:, :, i], nlag), lw=1.0,
                label=f"{nm} ($\\tau${_tau(ch[:, :, i]):.0f})")
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set_xlabel("lag"); ax.set_ylabel(r"$\rho$")
    ax.set_title("autocorrelation (is $\\tau$ real?)", fontsize=10)
    ax.legend(fontsize=6, ncol=2)

    # --- 3. tau growth ------------------------------------------------------
    ax = axes[0][2]
    n = ch.shape[0]
    ns = np.unique(np.linspace(max(50, n // 20), n, 12).astype(int))
    for (seed, c_, _), c in zip(chains, colors):
        taus = [max(_tau(c_[:m, :, i]) for i in range(ndim)) for m in ns]
        ax.plot(ns, np.array(ns) / np.array(taus), "o-", ms=3, color=c,
                label=f"seed {seed}")
    ax.axhline(50, color="crimson", ls="--", lw=1.2, label=r"emcee $n>50\tau$")
    ax.set_xlabel("n"); ax.set_ylabel(r"$n/\tau$")
    ax.set_title(r"convergence: does $n/\tau$ climb to 50?", fontsize=10)
    ax.legend(fontsize=7)

    # --- 4. sigma over DISJOINT quarters ------------------------------------
    ax = axes[1][0]
    q = n // 4
    tau_max = max(_tau(ch[:, :, i]) for i in range(ndim))
    neff_q = ch.shape[1] * q / tau_max
    floor = 100.0 / np.sqrt(2.0 * neff_q)
    for j, (k, lab) in enumerate(zip(_KEYS, _LBL)):
        base = _sigmas(ch, names, info, fsr, 0, n)[k]
        v = [100 * (_sigmas(ch, names, info, fsr, i * q, (i + 1) * q)[k] / base - 1)
             for i in range(4)]
        ax.plot([1, 2, 3, 4], v, "o-", ms=4, label=lab)
    ax.axhspan(-floor, floor, color="0.85", zorder=0,
               label=f"noise floor $\\pm${floor:.1f}%")
    ax.axhline(0, color="0.5", lw=0.7)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xlabel("disjoint quarter")
    ax.set_ylabel(r"$\sigma$ vs full-chain [%]")
    ax.set_title("stability: drift or noise?", fontsize=10)
    ax.legend(fontsize=7, ncol=2)

    # --- 5. N_eff and acceptance -------------------------------------------
    ax = axes[1][1]; ax.axis("off")
    lines = [f"{'seed':>6s} {'n':>6s} {'tau':>6s} {'n/tau':>7s} {'N_eff':>7s}"]
    for seed, c_, _ in chains:
        t_ = max(_tau(c_[:, :, i]) for i in range(ndim))
        lines.append(f"{seed:>6d} {c_.shape[0]:>6d} {t_:>6.0f} "
                     f"{c_.shape[0]/t_:>7.1f} {c_.shape[1]*c_.shape[0]/t_:>7.0f}")
    lines += ["", f"config   {config}   ({ndim} sampled dims)",
              f"sigma precision  ~{floor/2:.1f}%  on the full chain"]
    if len(chains) == 1:
        lines += ["", "SINGLE SEED: no scatter estimate.",
                  "Within-chain stationarity cannot detect",
                  "a chain confined to a sub-region."]
    ax.text(0.02, 0.97, "\n".join(lines), va="top", ha="left",
            family="monospace", fontsize=9, transform=ax.transAxes)

    # --- 6. MCMC vs Fisher --------------------------------------------------
    ax = axes[1][2]
    x = np.arange(4)
    for (seed, c_, _), c in zip(chains, colors):
        s = _sigmas(c_, names, info, fsr, 0, c_.shape[0])
        ax.plot(x, [s[k] / fisher[k] for k in _KEYS], "o-", ms=5, color=c,
                label=f"seed {seed}")
    ax.axhline(1.0, color="0.5", ls="--", lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels(_LBL)
    ax.set_ylabel(r"$\sigma_{\rm MCMC} / \sigma_{\rm Fisher}$")
    ax.set_title("estimator uplift (the result)", fontsize=10)
    ax.legend(fontsize=7)

    fig.suptitle(f"{tracer} — MCMC diagnostics, {config} "
                 f"({len(chains)} seed{'s' if len(chains) != 1 else ''}, "
                 f"{run_dir.name})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")

    return dict(tracer=tracer, n=n, tau=tau_max,
                neff=ch.shape[1] * n / tau_max, nseed=len(chains),
                ratio=[_sigmas(ch, names, info, fsr, 0, n)[k] / fisher[k]
                       for k in _KEYS],
                seed_sigmas=np.array([[_sigmas(c_, names, info, fsr, 0,
                                               c_.shape[0])[k] for k in _KEYS]
                                      for _, c_, _ in chains]))


def plot_summary(rows, config, out_path):
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    t = [r["tracer"] for r in rows]; x = np.arange(len(t))

    ax = axes[0]
    ax.bar(x, [r["n"] / r["tau"] for r in rows], color="steelblue")
    ax.axhline(50, color="crimson", ls="--", lw=1.2)
    ax.text(0.02, 0.92, r"emcee $n>50\tau$", color="crimson", fontsize=8,
            transform=ax.transAxes)
    ax.set_ylabel(r"$n/\tau$"); ax.set_title("convergence", fontsize=10)

    ax = axes[1]
    ax.bar(x, [r["neff"] for r in rows], color="seagreen")
    ax.set_ylabel(r"$N_{\rm eff}$")
    ax.set_title(r"effective samples ($=n_w\,n/\tau$)", fontsize=10)

    ax = axes[2]
    for j, lab in enumerate(_LBL):
        ax.plot(x, [r["ratio"][j] for r in rows], "o-", ms=5, label=lab)
    ax.axhline(1.0, color="0.5", ls="--", lw=1.0)
    ax.set_ylabel(r"$\sigma_{\rm MCMC}/\sigma_{\rm Fisher}$")
    ax.set_title("estimator uplift", fontsize=10); ax.legend(fontsize=7)

    ax = axes[3]
    if max(r["nseed"] for r in rows) > 1:
        for j, lab in enumerate(_LBL):
            ax.plot(x, [100 * r["seed_sigmas"][:, j].std()
                        / r["seed_sigmas"][:, j].mean() for r in rows],
                    "o-", ms=5, label=lab)
        ax.set_ylabel("seed scatter [%]"); ax.legend(fontsize=7)
        ax.set_title("seed-to-seed reproducibility", fontsize=10)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "single seed\n\nno scatter estimate —\nthe one check "
                "within-chain\ndiagnostics cannot replace",
                ha="center", va="center", fontsize=10, color="crimson",
                transform=ax.transAxes)
    for a in axes:
        a.set_xticks(x); a.set_xticklabels(t, rotation=45, fontsize=8)

    fig.suptitle(f"ShapeFit MCMC summary — {config}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_path}")


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True,
                   help="directory holding chain_{config}_{tracer}_seed*.npy.npz")
    p.add_argument("--config", default="marg", choices=["marg", "plain"])
    p.add_argument("--cov-name", default="windowed",
                   help="picks cov_{tracer}_{cov-name}.npz for the FISHER "
                        "reference -- must match what the chain was run on")
    p.add_argument("--tracers", nargs="+", default=_TRACERS, choices=_TRACERS)
    a = p.parse_args()

    tag = subset_tag(a.tracers, _TRACERS)
    # The covariance goes in the filename for the same reason subset_tag exists:
    # every entry point here writes a FIXED name, so a second run against a
    # different covariance would silently overwrite the first one's figures.
    # The default is unsuffixed so existing filenames do not move.
    cov_tag = "" if a.cov_name == "windowed" else f"_{a.cov_name}"
    rows = []
    for t in a.tracers:
        r = plot_tracer(a.run_dir, a.config, t,
                        plots_dir() / f"shapefit_mcmc_{a.config}{cov_tag}_{t}.png",
                        cov_name=a.cov_name)
        if r:
            rows.append(r)
    if rows:
        plot_summary(rows, a.config,
                     plots_dir() /
                     f"shapefit_mcmc_{a.config}{cov_tag}_summary{tag}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
