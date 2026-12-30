"""Fit BAO to noisy data and compare the scatter of the fits with the Fisher error.

The Fourier labels are Fisher errors: the scatter of the best fit if the model were
linear in the BAO dilations and every posterior Gaussian. This is the check of that
assumption at one (cosmology, N_tracers, tracer). It draws noisy power spectra from
the label's own likelihood, fits each one, and reports

  * the standard deviation and the central-68% half width of the fits over Fisher,
  * the share of fits more than 3 Fisher errors from the truth,
  * the outlier rate: the weight of a flat component beside the Fisher Gaussian,
  * a plot of the tails against what the same number of Gaussian fits would show.

It is a diagnostic. It changes no label and trains nothing.

What is simulated:

  * The likelihood is `fourier_space.build_prod_likelihood` in fiducial coordinates,
    as the labels are, and the Fisher error quoted is the label's.
  * A data vector is the model at the truth plus Gaussian noise from the covariance
    at the sampled cosmology and N. A non-Gaussian covariance is not covered.
  * Each fit maximizes the posterior over the dilations, b1 and the damping scales
    with the likelihood's priors; the broadband is linear and projected out exactly.
    Fits start at the truth and at offsets around it, and the lowest chi^2 is kept.
  * The dilations are fitted within DESI's +-20%, centered on the truth. In fiducial
    coordinates the truth is q' rather than 1, so a range centered on 1 could
    exclude it. Where the Fisher error approaches 10% this range, not the data, sets
    the scatter, and the share of fits on its edge says so.
  * `--fit-cov fiducial` fits with the covariance at the fiducial cosmology, as DESI
    does, while the noise still has the covariance at the sampled one.

Noise realization i of `--seed s` is the same random vector at every point of one
tracer. That makes differences between cosmologies or counts precise, but such runs
are correlated and are not independent tests; change `--seed` for independent noise.

Usage (from bao/, emulator env):
    python realization_fits.py run ELG2 --K 1000 --nproc 16
    python realization_fits.py run ELG2 --Om 0.45 --N-tracers 1.4e6 --K 1000 --nproc 16
    python realization_fits.py report A.npz B.npz      # table, and one tail plot for up to 3

`run` writes one .npz to `data_root("bao")/realization_fits/` and the plot to
`plots/`. A worker peaks near 8 GB while it builds the likelihood: check the free
memory first. 1,000 fits of an anisotropic bin on 16 workers take roughly 15 minutes;
BGS and QSO (isotropic) are several times faster.
"""
from __future__ import annotations

import argparse
import ast
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from tracer_forecast_emulator import util

SEED_STRIDE = 100_000
# Starting offsets from the truth. A noisy spectrum can have more than one minimum.
Q_OFFSETS = (0.0, -0.06, 0.06, -0.12, 0.12)
QPAR_OFFSETS = (-0.08, 0.08)  # q_par alone: the weaker direction of an anisotropic fit
MAX_PLOTTED = 3


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------
@dataclass
class Problem:
    """One point's model, noise and fit configuration.

    `names` are the parameters fitted by the optimizer, dilations included; the
    linear ones enter only through `broadband`, the matrix of their responses.
    """
    model: Callable[[Dict[str, float]], np.ndarray]
    truth: Dict[str, float]
    names: List[str]
    priors: Dict[str, tuple]      # name -> (mean, sigma), the Gaussian ones
    lo: np.ndarray
    hi: np.ndarray
    broadband: np.ndarray
    cov_draw: np.ndarray
    cov_fit: np.ndarray
    cov_q: np.ndarray             # Fisher covariance of the dilations

    def __post_init__(self):
        self.q_names = [n for n in self.names if n.startswith("q")]
        self.x_true = np.array([self.truth[n] for n in self.names])
        self.mean = self.model(self.truth)
        self.L_draw = np.linalg.cholesky(self.cov_draw)
        self.L_fit = np.linalg.cholesky(self.cov_fit)
        self.Q, _ = np.linalg.qr(np.linalg.solve(self.L_fit, self.broadband))

    def draw(self, seed: int) -> np.ndarray:
        z = np.random.default_rng(seed).standard_normal(self.mean.size)
        return self.mean + self.L_draw @ z

    def _starts(self):
        def at(offsets):
            x = self.x_true.copy()
            for n, d in offsets.items():
                x[self.names.index(n)] += d
            return np.clip(x, self.lo + 1e-6, self.hi - 1e-6)
        out = [at({n: d for n in self.q_names}) for d in Q_OFFSETS]
        if "qpar" in self.q_names:
            out += [at({"qpar": d}) for d in QPAR_OFFSETS]
        return out

    def fit(self, data: np.ndarray) -> np.ndarray:
        """Best fit: the values of `names`, then chi^2 there, chi^2 at the truth,
        whether the optimizer converged, and the number of model calls it reports."""
        from scipy.optimize import least_squares

        white = np.linalg.solve(self.L_fit, data)

        def residuals(x):
            p = {**self.truth, **dict(zip(self.names, x))}
            r = white - np.linalg.solve(self.L_fit, self.model(p))
            r = r - self.Q @ (self.Q.T @ r)
            return np.concatenate([r, [(p[n] - m) / s for n, (m, s) in self.priors.items()]])

        best, chi2, n_calls = None, np.inf, 0
        for x0 in self._starts():
            sol = least_squares(residuals, x0, bounds=(self.lo, self.hi),
                                x_scale=np.maximum(np.abs(x0), 0.1), xtol=1e-10, ftol=1e-12)
            n_calls += sol.nfev
            c = float(np.sum(sol.fun ** 2))
            if c < chi2:
                best, chi2 = sol, c
        chi2_true = float(np.sum(residuals(self.x_true) ** 2))
        return np.concatenate([best.x, [chi2, chi2_true, float(best.success), n_calls]])


def _symmetric(C):
    C = np.asarray(C, dtype=np.float64)
    return 0.5 * (C + C.T)


def build_problem(tracer: str, sample: Dict[str, float], fit_cov: str = "theta") -> Problem:
    """The label's likelihood at `sample` (cosmology and N_tracers) as a `Problem`."""
    from tracer_forecast_emulator.bao import core, fourier_space as fs

    info = fs.build_prod_likelihood(sample, tracer_bin=tracer, coords="fiducial")
    like, obs = info["likelihood"], info["observable"]
    C = _symmetric(info["cov_components"]["C_total"])
    C_fit = C
    if fit_cov == "fiducial":
        fid = {**util.fiducial_sample("bao"), "N_tracers": sample["N_tracers"]}
        C_fit = _symmetric(fs.build_prod_likelihood(
            fid, tracer_bin=tracer, coords="fiducial")["cov_components"]["C_total"])
    cov_q = np.linalg.inv(fs._q_fisher_from_bao_likelihood_info(info))

    varied = {str(p): p for p in like.varied_params}
    linear = [n for n in varied if n[:2] in ("al", "bl")]
    names = [n for n in varied if n not in linear]
    # The build does not return every varied parameter (dbeta): those take the
    # likelihood's own value.
    truth = {**{n: float(p.value) for n, p in varied.items()},
             **{n: float(v) for n, v in info["params"].items()},
             **{n: 0.0 for n in linear}}
    priors, lo, hi = {}, [], []
    for n in names:
        prior = varied[n].prior
        if getattr(prior, "dist", None) == "norm":
            priors[n] = (float(prior.loc), float(prior.scale))
        a, b = map(float, prior.limits)
        if n.startswith("q"):
            a, b = a * truth[n], b * truth[n]
        elif n == "b1":  # keep the upper edge away from a high true bias
            b = max(b, 2.0 * truth[n])
        lo.append(a)
        hi.append(b)

    def model(p):
        like(**p)
        return np.array(obs.flattheory, dtype=np.float64)

    base = model(truth)
    broadband = np.stack([model({**truth, n: 1.0}) - base for n in linear], axis=1)
    return Problem(model=model, truth=truth, names=names, priors=priors, lo=np.array(lo),
                   hi=np.array(hi), broadband=broadband, cov_draw=C, cov_fit=C_fit, cov_q=cov_q)


def _worker(task):
    tracer, sample, fit_cov, seeds = task
    pb = build_problem(tracer, sample, fit_cov)
    fits = np.array([pb.fit(pb.draw(s)) for s in seeds])
    meta = dict(nl=np.array(pb.names), qn=np.array(pb.q_names), cov_q=pb.cov_q,
                truth=np.array([pb.truth[n] for n in pb.q_names]),
                truth_all=str({n: pb.truth[n] for n in pb.names}),
                lo=pb.lo, hi=pb.hi, ndata=pb.mean.size)
    return fits, meta


def run_fits(tracer: str, sample: Dict[str, float], K: int, seed: int = 0, nproc: int = 1,
             fit_cov: str = "theta") -> Dict[str, object]:
    """K noisy fits at one point; the dict `report` reads (and `run` saves)."""
    seeds = [seed * SEED_STRIDE + i for i in range(K)]
    nproc = min(nproc, K)
    if nproc == 1:
        res, meta = _worker((tracer, sample, fit_cov, seeds))
    else:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS"):
            os.environ[v] = "1"  # inherited by the workers: one BLAS thread each
        chunks = [seeds[i::nproc] for i in range(nproc)]
        # An executor raises if a worker is killed; Pool.map would wait forever.
        with ProcessPoolExecutor(nproc, mp_context=mp.get_context("spawn")) as pool:
            parts = list(pool.map(_worker, [(tracer, sample, fit_cov, c) for c in chunks]))
        order = np.argsort(np.concatenate(chunks))
        res, meta = np.concatenate([p[0] for p in parts])[order], parts[0][1]
    return dict(res=res, tracer=tracer, sample=str({k: float(v) for k, v in sample.items()}),
                fit_cov=fit_cov, seed=seed, **meta)


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def outlier_rate(x, cov, lo, hi):
    """Outlier rate of fractional offsets `x` (n, d) and its 68% range.

    Two components: the Fisher Gaussian `cov`, whose mass outside [lo, hi] lands on
    the edge of the fit range, and outliers, spread evenly over the range except for
    a free share that lands on the edge. Returns (rate, low, high) by maximum
    likelihood, the range from the profile likelihood.
    """
    from scipy.optimize import brentq, minimize_scalar
    from scipy.stats import multivariate_normal

    x, lo, hi = np.atleast_2d(x), np.asarray(lo, float), np.asarray(hi, float)
    tol = 1e-3 * np.sqrt(np.diag(cov))
    on_edge = ((x < lo + tol) | (x > hi - tol)).any(axis=1)
    core = multivariate_normal(np.zeros(len(lo)), cov)
    density = np.atleast_1d(core.pdf(x[~on_edge]))
    flat = 1.0 / np.prod(hi - lo)
    inside = float(core.cdf(hi, lower_limit=lo))
    n_edge = int(on_edge.sum())

    def nll(f, e):
        edge = (1 - f) * (1 - inside) + f * e
        return -(np.log((1 - f) * density + f * (1 - e) * flat).sum()
                 + (n_edge * np.log(max(edge, 1e-300)) if n_edge else 0.0))

    def profile(f):
        return min(minimize_scalar(lambda e: nll(f, e), bounds=(0.0, 1.0), method="bounded").fun,
                   nll(f, 0.0))

    # The likelihood is a mixture, so -ln L is convex in the rate: one minimum, and
    # one crossing of the 68% level on each side of it unless the rate reaches 0.
    top = 1.0 - 1e-9
    best = minimize_scalar(profile, bounds=(0.0, top), method="bounded",
                           options=dict(xatol=1e-6))
    f, floor = (best.x, best.fun) if best.fun < profile(0.0) else (0.0, profile(0.0))
    excess = lambda g: profile(g) - floor - 0.5
    low = brentq(excess, 0.0, f, xtol=1e-6) if f > 0 and excess(0.0) > 0 else 0.0
    high = brentq(excess, f, top, xtol=1e-6) if excess(top) > 0 else 1.0
    return float(f), float(low), float(high)


def summarize(run) -> Dict[str, object]:
    """The statistics of one run (an open .npz or the dict from `run_fits`)."""
    q = [str(n) for n in run["qn"]]
    names = [str(n) for n in run["nl"]]
    cols = [names.index(n) for n in q]
    truth = np.asarray(run["truth"], float)
    x = run["res"][:, cols] / truth - 1.0
    cov = np.asarray(run["cov_q"]) / np.outer(truth, truth)
    lo, hi = run["lo"][cols] / truth - 1.0, run["hi"][cols] / truth - 1.0
    s = np.sqrt(np.diag(cov))
    tol = 1e-3 * s
    std = x.std(axis=0, ddof=1)
    f, f_lo, f_hi = outlier_rate(x, cov, lo, hi)
    return dict(
        tracer=str(run["tracer"]), sample=ast.literal_eval(str(run["sample"])),
        fit_cov=str(run["fit_cov"]), K=len(x), q=q, sigma=s, pulls=x / s,
        std=std / s, r68=np.subtract(*np.percentile(x, [84.135, 15.865], axis=0)) / 2 / s,
        bias=x.mean(axis=0) / s, beyond3=(np.abs(x) > 3 * s).mean(axis=0),
        edge=((x < lo + tol) | (x > hi - tol)).mean(axis=0),
        rate=f, rate_lo=f_lo, rate_hi=f_hi,
        failed=1.0 - run["res"][:, len(names) + 2].mean())


def describe(s) -> str:
    """Tracer, count, and whatever differs from the fiducial cosmology."""
    fid = util.fiducial_sample("bao")
    moved = [f"{k}={v:g}" for k, v in s["sample"].items()
             if k in fid and not np.isclose(v, fid[k])]
    out = f"{s['tracer']} N={s['sample']['N_tracers']:,.0f} " + (" ".join(moved) or "fiducial")
    return out + (" (fiducial fit cov)" if s["fit_cov"] == "fiducial" else "")


def table(summaries) -> str:
    L = ["| run | K | fit | Fisher error | std / Fisher | 68% / Fisher | bias / Fisher | "
         "beyond 3 sigma | on the range edge | outlier rate (68%) |", "|" + "---|" * 10]
    for s in summaries:
        for j, q in enumerate(s["q"]):
            err = s["std"][j] / np.sqrt(2 * s["K"])  # a Gaussian's; heavy tails widen it
            rate = (f"{s['rate']:.1%} ({s['rate_lo']:.1%} to {s['rate_hi']:.1%})" if j == 0 else "")
            L.append(f"| {describe(s) if j == 0 else ''} | {s['K']} | {q} | {s['sigma'][j]:.2%} | "
                     f"{s['std'][j]:.3f} ± {err:.3f} | {s['r68'][j]:.3f} | {s['bias'][j]:+.2f} | "
                     f"{s['beyond3'][j]:.1%} | {s['edge'][j]:.1%} | {rate} |")
    L += ["", "A Gaussian puts 0.3% beyond 3 sigma. Fits on the range edge are cut off at 20% "
              "from the truth, so their scatter is a lower limit."]
    for s in summaries:
        if s["failed"]:
            L.append(f"{describe(s)}: {s['failed']:.1%} of the fits did not converge.")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# tail plot
# ---------------------------------------------------------------------------
_TITLES = {"qpar": r"$D_H/r_d$", "qper": r"$D_M/r_d$", "qiso": r"$D_V/r_d$"}
_INK, _MUTED, _GRID, _BAND = "#191919", "#666666", "#e8e7e2", "#d9d9d6"
_LINES = ("#257de0", "#f47230", "#00b894")


def plot_tails(summaries, out_path) -> Path:
    """Share of fits further from the truth than x Fisher errors, against a Gaussian
    and the 95% band that the same number of Gaussian fits would fall in."""
    import matplotlib.pyplot as plt
    from scipy import stats

    if len(summaries) > MAX_PLOTTED:
        raise ValueError(f"at most {MAX_PLOTTED} runs per plot, got {len(summaries)}")
    panels = [q for q in _TITLES if any(q in s["q"] for s in summaries)]
    K = min(s["K"] for s in summaries)
    floor = 0.5 / max(s["K"] for s in summaries)
    x = np.linspace(0, 5, 501)
    p = 2 * stats.norm.sf(x)
    fig, axes = plt.subplots(1, len(panels), figsize=(1 + 5 * len(panels), 5.6),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    for ax, q in zip(axes, panels):
        band = [np.maximum(stats.binom.ppf(c, K, p) / K, floor) for c in (0.025, 0.975)]
        ax.fill_between(x, *band, color=_BAND, lw=0, label=f"{K:,} Gaussian fits (95%)")
        ax.plot(x, p, color=_INK, lw=2, ls=(0, (5, 2)), label="Fisher (Gaussian)")
        for s, color in zip(summaries, _LINES):
            if q not in s["q"]:
                continue
            pull = np.abs(s["pulls"][:, s["q"].index(q)])
            share = (pull[:, None] > x).mean(axis=0)
            shown = share > 0
            ax.plot(x[shown], share[shown], color=color, lw=2, label=describe(s))
            if s["edge"][s["q"].index(q)] > 0 and not shown[-1]:
                ax.annotate("fit range\nends here", (x[shown][-1], share[shown][-1]), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=9, color=_MUTED)
        ax.set(yscale="log", xlim=(0, 5), ylim=(floor, 1.15), title=_TITLES[q],
               xlabel="Distance from the truth, in Fisher errors")
        ax.grid(color=_GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, which="both", colors=_MUTED)
    ticks = [t for t in (1, 0.1, 0.01, 0.001, 1e-4) if t >= floor]
    axes[0].set_yticks(ticks, [f"{100 * t:g}%" for t in ticks])
    axes[0].set_ylabel("Share of fits further off than this")
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    rows = -(-len(handles) // len(panels))
    fig.tight_layout(rect=(0, 0, 1, 0.98 - 0.045 * rows))
    fig.legend(handles.values(), handles.keys(), loc="upper left", ncol=len(panels), frameon=False)
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)
    return Path(out_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _run_name(tracer, sample, K, seed, fit_cov) -> str:
    """Names the point and the commit, so runs of two versions do not collide."""
    fid = util.fiducial_sample("bao")
    moved = "".join(f"_{k}{sample[k]:g}" for k in fid if not np.isclose(sample[k], fid[k]))
    commit = util.git_provenance()["git_commit"][:7]
    return (f"{tracer}{moved or '_fid'}_N{sample['N_tracers']:.0f}_K{K}_seed{seed}"
            f"_{fit_cov}_{commit}")


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="make and fit noisy data at one point, then report")
    run.add_argument("tracer", choices=[t for t in util.tracers_for("bao") if t != "Lya_QSO"],
                     help="Lya_QSO has its own forecast (lya.py) and is not covered")
    run.add_argument("--N-tracers", type=float, default=None,
                     help="tracer count (default: DR1's)")
    for k, v in util.fiducial_sample("bao").items():
        run.add_argument(f"--{k}", type=float, default=v, help=f"default {v:g}")
    run.add_argument("--K", type=int, default=1000,
                     help="number of noisy fits (default 1000; the 3-sigma tail needs about that many)")
    run.add_argument("--seed", type=int, default=0, help="which block of noise realizations")
    run.add_argument("--nproc", type=int, default=1, help="worker processes, up to 8 GB each")
    run.add_argument("--fit-cov", choices=("theta", "fiducial"), default="theta",
                     help="cosmology of the covariance used in the fit; the noise always uses the sampled one")
    run.add_argument("--out", type=Path, default=None, help="output .npz (default: named from the point)")
    rep = sub.add_parser("report", help="table and tail plot of saved runs")
    rep.add_argument("files", nargs="+", type=Path)
    for p in (run, rep):
        p.add_argument("--plot", type=Path, default=None, help="tail plot path (default: in plots/)")
    return ap


def main(argv=None) -> None:
    ap = _parser()
    args = ap.parse_args(argv)
    if args.command == "report":
        summaries = []
        for f in args.files:
            with np.load(f) as d:
                summaries.append(summarize(dict(d)))
        stem = args.files[0].stem + (f"_and_{len(args.files) - 1}_more" if len(args.files) > 1 else "")
    else:
        if not 2 <= args.K <= SEED_STRIDE:
            ap.error(f"--K must be between 2 and {SEED_STRIDE}")
        sample = {k: getattr(args, k) for k in util.fiducial_sample("bao")}
        sample["N_tracers"] = args.N_tracers or util.dr1_ntracers(args.tracer)
        stem = _run_name(args.tracer, sample, args.K, args.seed, args.fit_cov)
        out = args.out or util.data_root("bao") / "realization_fits" / f"{stem}.npz"
        if out.exists():
            ap.error(f"{out} exists; read it with `report`, or choose another --out or --seed")
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        run = run_fits(args.tracer, sample, args.K, args.seed, args.nproc, args.fit_cov)
        np.savez(out, **run, **util.git_provenance(), **util.pinned_dependency_provenance())
        print(f"{args.K} fits in {time.time() - t0:.0f} s -> {out}\n")
        summaries = [summarize(run)]
    print(table(summaries))
    if len(summaries) > MAX_PLOTTED:
        print(f"\nNo plot: it holds at most {MAX_PLOTTED} runs.")
        return
    plot = args.plot or util.plots_dir() / f"bao_realization_fits_{stem}.png"
    print(f"\ntail plot -> {plot_tails(summaries, plot)}")


if __name__ == "__main__":
    main()
