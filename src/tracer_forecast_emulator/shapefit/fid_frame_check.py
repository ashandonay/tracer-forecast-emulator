#!/usr/bin/env python
"""Validate the fiducial-coordinates labels against references rebuilt at theta.

WHAT THIS ANSWERS
-----------------
The thecov kernels and DESI's window matrix are survey geometry built from
randoms placed with fiducial distances. `coords='theta'` combines them with a
P(k) in theta's own coordinates, so off the fiducial the covariance's geometry
belongs to a different universe. `coords='fiducial'` (the `covar` labels)
forecasts in DESI's coordinates instead, where that geometry is exact and theta
enters through q' = D_theta / D_fid. This scores both against the forecast that
is exact by construction: the survey geometry rebuilt at theta. It is the
ShapeFit counterpart of `bao/fid_frame_check.py` and reuses its window builder.

THE ARMS
--------
Per (tracer, Omega_m), at the tracer's z_eff and DR1 N, all through
`fourier_space.build_prod_likelihood`:

    prod  theta coordinates, fiducial kernels and window   <- `covar_thetacoords`
    fid   coords='fiducial', fiducial kernels and window    <- `covar` labels
    ref   theta coordinates, kernels AND window rebuilt at
          theta (randoms placed with theta's distances)     <- reference

Every arm is compared in the labels' own quantities (sigma and rho of the mean
labels' qiso, qap, f_sigmar, m), each through its own map to them.

THE FIT RANGE
-------------
DESI fits [0.02, 0.2] in fiducial-coordinate k, which is [0.02, 0.2] / q'_iso
in theta's k. The reference keeps its bins inside that range. Where q'_iso < 1
the top of it is past 0.2, so a reference built to kmax 0.36 is used where one
exists (bao's builds serve for the tracers whose sample the two analyses
share). Otherwise the reference ends at 0.2 and cannot reach the top of the
range; `fidM` is the fid arm cut to what the reference can see
(k_fid <= kmax_ref q'_iso). The plot shows `fidM` where it differs from `fid`.

The cut is isotropic, but the fiducial-unit cut is mu-dependent in theta's k
(q'_par != q'_per), so the two coordinate systems truncate the quadrupole's
information differently. Every arm is therefore scored with l = 0, 2 (DESI's
data vector) and with the hexadecapole added to every arm (l = 0, 2, 4), which
removes that truncation from the comparison.

Restricting bins is done on the Fisher: F_sub = D_sub^T C_sub^-1 D_sub + P,
with D by central finite differences through the likelihood and P the prior
precisions. Do not take P as F_desilike - D^T C^-1 D: the derivatives differ
at the 1e-4 level, and cutting to a sub-range amplifies that residual into
the result. `fd` in each row is the full-range check against desilike.

INPUTS
------
- reference kernels: `thecov_kernels.py --analysis shapefit --omega-m OM`
  (hours per point), the same files `frozen_kernel_check.py` uses;
- the theta-placed window: `fid_frame_check.py build-window` (~90 s each),
  shared with bao's check (the window depends on the tracer's randoms only).
`list` shows what is on disk; `score` skips what is missing.

Usage (from shapefit/, emulator env):
    python fid_frame_check.py list
    python fid_frame_check.py null --tracers LRG2
    python fid_frame_check.py build-window --tracers LRG3 --omega-m 0.8
    python fid_frame_check.py score --tracers LRG2 --omega-m 0.2 0.5
    python fid_frame_check.py plot
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
import re
from pathlib import Path

from tracer_forecast_emulator.shapefit import core as sf_core  # noqa: E402
import numpy as np  # noqa: E402
from tracer_forecast_emulator.bao import core as bao_core  # noqa: E402
from tracer_forecast_emulator.bao import fid_frame_check as bao_ffc  # noqa: E402
from tracer_forecast_emulator.shapefit import fourier_space as fs  # noqa: E402
from tracer_forecast_emulator.shapefit import frozen_kernel_check as fkc  # noqa: E402
from tracer_forecast_emulator.shapefit import window_matrix as wmx  # noqa: E402
from tracer_forecast_emulator.util import (get_tracer_config, jeffreys, logs_dir,  # noqa: E402
                                           plots_dir, thecov_kernel_path, tracer_area)

FIT_KMIN, KMAX, DK = 0.02, fkc.KMAX_COV, 0.005
# A reference at q'_iso < 1 needs kernels past 0.2; bao's long builds end here.
KMAX_LONG = 0.36
# Tracers whose bao and ShapeFit samples are the same catalog (LRG3 is not:
# bao fits LRG3_ELG1).
_SAME_SAMPLE = ("BGS", "LRG1", "LRG2", "QSO")
# Finite differences against desilike's derivatives on the full range: far
# below the effects scored, which are percent-level.
FD_TOL = 5e-3
TRACERS = [t for t in fkc.TRACERS if t != "ELG2"]   # ShapeFit DR1 fits no ELG2
ELL_SETS = {"02": (0, 2), "024": (0, 2, 4)}
_SIG = fs.TARGET_NAMES[:4]
_RHO = fs.TARGET_NAMES[4:]


def _om_fid():
    return float(bao_core.FID_COSMOLOGY["Om"])


def _is_fiducial(om):
    return abs(om - _om_fid()) < 1e-9


# ---------------------------------------------------------------------------
# the reference's geometry
# ---------------------------------------------------------------------------
def reference_kernels(tracer, om, qiso=1.0):
    """(path, kmax) of the reference kernels at this Omega_m, or (None, None).

    Where q'_iso < 1 the fiducial-unit range reaches 0.2 / q'_iso in theta's k,
    so a build past 0.2 is preferred. A kernel depends only on the tracer's
    randoms and its k grid, so bao's builds serve wherever the two analyses
    use the same sample (`_SAME_SAMPLE`)."""
    for kmax in ((KMAX_LONG, KMAX) if qiso < 1 else (KMAX,)):
        dirs = ["shapefit"] + (["bao"] if kmax != KMAX and tracer in _SAME_SAMPLE else [])
        for analysis in dirs:
            std = thecov_kernel_path(tracer, 1.0, fkc.KERNEL_KMIN, analysis, kmax, omega_m=om)
            for p in (std.with_name(std.stem + "_kmodes1000.npz"), std):
                if bao_ffc._kernels_complete(p):
                    return p, kmax
    return None, None


def available_omegas(tracer):
    """Omega_m values with reference kernels on disk for `tracer` at DR1 N."""
    d = thecov_kernel_path(tracer, 1.0, fkc.KERNEL_KMIN, "shapefit", KMAX, omega_m=0.3).parent
    pat = re.compile(rf"kernels_{re.escape(tracer)}_n1\.0_kmin0\.01_kmax0\.2_om([\d.]+)\.npz$")
    return sorted(float(m.group(1)) for f in d.iterdir() if (m := pat.match(f.name)))


def theta_window_path(tracer, om):
    return bao_ffc.theta_window_path(tracer, bao_ffc.Point(float(om)))


def build_theta_window(tracer, om):
    return bao_ffc.build_theta_window(tracer, bao_ffc.Point(float(om)))


# ---------------------------------------------------------------------------
# the arms
# ---------------------------------------------------------------------------
def _theta(tracer, om):
    return sf_core._to_shapefit_cosmo_params(fkc._sample_for(tracer, om, 1.0))


def dilation(tracer, om):
    """(q'_iso, q'_par, q'_per) at the tracer's z_eff."""
    z = float(get_tracer_config(tracer, data_release="dr1")["z_eff"])
    cosmo = bao_core.get_cosmo(("DESI", dict(_theta(tracer, om))))
    q = sf_core.fiducial_dilation(cosmo, z)
    qiso, qap = float(q["qiso"]), float(q["qap"])
    qper = qiso / qap ** (1 / 3)
    return qiso, qap * qper, qper


def _build(tracer, om, coords, ells, extra=None, kmax=KMAX):
    """The production build at (tracer, Omega_m), observing `ells` up to `kmax`.
    The window matrix is read inside the call, so a `_theta_window` around it
    applies."""
    cfg = get_tracer_config(tracer, data_release="dr1")
    wmx._WM_CACHE.clear()
    kw = dict(tracer_bin=tracer, zrange=tuple(cfg["zrange"]), z_eff=float(cfg["z_eff"]),
              area=tracer_area(tracer, "dr1"), windowed_cov=True,
              wmatrix=wmx.fit_wmatrix(tracer, kmax=kmax, projsout=tuple(ells)),
              coords=coords, ells=tuple(ells))
    if kmax != KMAX:
        kw["klim_spec"] = (FIT_KMIN, kmax, DK)
    sample = fkc._sample_for(tracer, om, 1.0)
    with fkc._spy(extra or {}) as cap:
        info = fs.build_prod_likelihood(sample, **kw)
    if "C" not in cap:
        raise RuntimeError(f"{tracer}: the windowed covariance never ran")
    return info


def reference_info(tracer, om, ells, qiso):
    kernels, kmax = reference_kernels(tracer, om, qiso)
    with bao_ffc._kernel_file(kernels), \
            bao_ffc._theta_window(tracer, bao_ffc.Point(float(om)), None):
        extra = {} if _is_fiducial(om) else dict(
            cosmo=bao_core.get_cosmo(("DESI", dict(_theta(tracer, om)))),
            true_omega_m=float(om))
        info = _build(tracer, om, "theta", ells, extra, kmax=kmax)
    return info, kernels, kmax


# ---------------------------------------------------------------------------
# the Fisher
# ---------------------------------------------------------------------------
def _prior_precision(info, names):
    varied = {str(p): p for p in info["likelihood"].varied_params}
    return np.diag([1.0 / float(varied[n].prior.scale) ** 2
                    if getattr(varied[n].prior, "dist", None) == "norm" else 0.0
                    for n in names])


def pieces(info):
    """(F, names, D, C, P, k): desilike's Fisher (for the check only), the
    finite-difference Jacobian of the windowed mean, the data covariance, the
    prior precisions and the k of every data-vector bin."""
    F, names = fs.fisher_matrix(info["likelihood"], info["params"])
    like, obs = info["likelihood"], info["observable"]
    varied = {str(p): p for p in like.varied_params}
    base = {n: float(info["params"].get(n, varied[n].value)) for n in names}

    def model(p):
        like(**{**base, **p})
        return np.array(obs.flattheory, dtype=np.float64)

    D = []
    for n in names:
        pr = varied[n].prior
        h = 1e-4 * (float(pr.scale) if getattr(pr, "dist", None) == "norm"
                    else max(abs(base[n]), 1.0))
        D.append((model({n: base[n] + h}) - model({n: base[n] - h})) / (2 * h))
    model({})
    D = np.array(D).T
    C = np.asarray(info["cov_components"]["C_total"], dtype=np.float64)
    P = _prior_precision(info, names)
    k = np.concatenate([np.asarray(kk) for kk in obs.k])
    return F, names, D, C, P, k


def targets(info, pc, sel):
    """The ten label targets from the Fisher over the bins `sel`, through the
    arm's own map to the mean labels' quantities."""
    F, names, D, C, P, _ = pc
    Fs = D[sel].T @ np.linalg.solve(C[np.ix_(sel, sel)], D[sel]) + P
    saved = fs.fisher_matrix
    fs.fisher_matrix = lambda like, params: (Fs, names)
    try:
        return dict(zip(fs.TARGET_NAMES,
                        fs.fisher_cov_to_emulator_targets(fs._sf_fisher_reduction(info))))
    finally:
        fs.fisher_matrix = saved


def _bins(k, lo, hi):
    return (k - DK / 2 >= lo - 1e-9) & (k + DK / 2 <= hi + 1e-9)


def _fd_check(info, pc):
    """max |sigma / sigma_desilike - 1| of the hand-built Fisher on the full
    range: how well the finite differences reproduce desilike's derivatives."""
    t = targets(info, pc, np.ones(pc[5].size, bool))
    d = dict(zip(fs.TARGET_NAMES,
                 fs.fisher_cov_to_emulator_targets(fs._sf_fisher_reduction(info))))
    return float(max(abs(t[n] / d[n] - 1.0) for n in _SIG))


def _compare(t, r):
    return {"sigma": [float(t[n] / r[n]) for n in _SIG],
            "drho": [float(t[n] - r[n]) for n in _RHO],
            "dj_tgt": float(jeffreys(fkc.target_cov(t), fkc.target_cov(r)))}


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------
def _missing(tracer, om, qiso=1.0):
    if reference_kernels(tracer, om, qiso)[0] is None:
        return f"no reference kernels for {tracer} at Omega_m = {om:.4f}"
    if not _is_fiducial(om) and not theta_window_path(tracer, om).exists():
        return (f"no theta window for {tracer} at Omega_m = {om:.4f}: run "
                f"build-window --tracers {tracer} --omega-m {om:g}")
    return None


def score(tracer, om, ells=(0, 2, 4)):
    """One (tracer, Omega_m, ells) row: each arm's sigma / sigma_ref, rho - rho_ref
    and target-space D_J against the reference."""
    qiso, qpar, qper = dilation(tracer, om)
    why = _missing(tracer, om, qiso)
    if why:
        raise FileNotFoundError(why)

    ref, kernels, kmax_ref = reference_info(tracer, om, ells, qiso)
    fid = _build(tracer, om, "fiducial", ells)
    prod = _build(tracer, om, "theta", ells)
    pr, pf, pp = pieces(ref), pieces(fid), pieces(prod)

    sel_ref = _bins(pr[5], FIT_KMIN / qiso, KMAX / qiso)
    sel_fidM = _bins(pf[5], FIT_KMIN, min(KMAX, kmax_ref * qiso))
    t_ref = targets(ref, pr, sel_ref)
    arms = {"fid": targets(fid, pf, np.ones(pf[5].size, bool)),
            "fidM": targets(fid, pf, sel_fidM),
            "prod": targets(prod, pp, np.ones(pp[5].size, bool))}
    row = {"tracer": tracer, "om": float(om), "ells": list(ells),
           "qiso": qiso, "qpar": qpar, "qper": qper, "kernels": kernels.name, "kmax_ref": kmax_ref,
           "ref_bins": int(sel_ref.sum()), "fidM_bins": int(sel_fidM.sum()),
           "bins": int(pf[5].size),
           "fd": max(_fd_check(ref, pr), _fd_check(fid, pf)),
           "ref": {n: float(t_ref[n]) for n in fs.TARGET_NAMES}}
    for a, t in arms.items():
        row[a] = _compare(t, t_ref)
    return row


def _print_row(r):
    print(f"\n{r['tracer']} Omega_m={r['om']:.4f} l={tuple(r['ells'])}  "
          f"q'_iso {r['qiso']:.4f} (par {r['qpar']:.4f}, per {r['qper']:.4f})  "
          f"ref bins {r['ref_bins']}/{r['bins']}, fidM bins {r['fidM_bins']}  "
          f"fd {r['fd']:.1e}", flush=True)
    print(f"  {'arm':<5} sigma/ref (" + ", ".join(n[6:] for n in _SIG)
          + ")            max|drho|  D_J tgt")
    for a in ("fid", "fidM", "prod"):
        m = r[a]
        print(f"  {a:<5} " + "  ".join(f"{x:.4f}" for x in m["sigma"])
              + f"   {max(abs(x) for x in m['drho']):.4f}    {m['dj_tgt']:.4f}", flush=True)


def default_results_path():
    return Path(logs_dir("shapefit")) / "fid_frame_check.jsonl"


def null_test(tracer):
    """At the fiducial: the finite-difference Fisher reproduces desilike's
    (within FD_TOL) and the fid arm equals production (within 1e-4; the mean
    map's DESI fiducial differs from the explicit one at ~1e-6). Returns
    True when both hold."""
    om = _om_fid()
    ok = True
    for ells in ELL_SETS.values():
        fid = _build(tracer, om, "fiducial", ells)
        prod = _build(tracer, om, "theta", ells)
        pf, pp = pieces(fid), pieces(prod)
        full = np.ones(pp[5].size, bool)
        tf, tp = targets(fid, pf, full), targets(prod, pp, full)
        d_fd = _fd_check(prod, pp)
        d_fp = max(max(abs(x - 1) for x in _compare(tf, tp)["sigma"]),
                   max(abs(x) for x in _compare(tf, tp)["drho"]))
        print(f"{tracer} l={ells} null: FD/desilike {d_fd:.1e}   fid/prod at fiducial {d_fp:.1e}")
        ok = ok and d_fd < FD_TOL and d_fp < 1e-4
    return ok


# ---------------------------------------------------------------------------
# the figure
# ---------------------------------------------------------------------------
def plot(rows, out):
    """sigma/sigma_ref, old (prod) against new (fid, or fidM where the reference
    could not reach the fid arm's k range), one panel per tracer, l = 0, 2 on
    top and l = 0, 2, 4 below."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    last = {(r["tracer"], round(r["om"], 4), tuple(r["ells"])): r for r in rows}
    tracers = [t for t in TRACERS if any(k[0] == t for k in last)]
    old_c, new_c, ink, muted, band = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e6e5e0"
    marks = ("o", "s", "D", "P")
    offs = (-0.21, -0.07, 0.07, 0.21)
    ylo, yhi = 0.70, 1.30
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "text.color": ink})
    oms = {t: sorted({k[1] for k in last if k[0] == t}) for t in tracers}
    width = max(12.0, sum(max(2.6, 1.0 * len(oms[t])) for t in tracers))
    fig, axes = plt.subplots(2, len(tracers), figsize=(width, 9), sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": [max(1, len(oms[t])) for t in tracers]})
    for row_axes, ells, rlab in zip(axes, ((0, 2), (0, 2, 4)),
                                    ("l = 0, 2 (DESI's data vector)",
                                     "l = 0, 2, 4 (truncation-insensitive)")):
        for ax, t in zip(row_axes, tracers):
            ax.axhline(1.0, color=muted, lw=1, zorder=1)
            ax.axhspan(0.98, 1.02, color=band, zorder=0, lw=0)
            ticks = []
            for i, om in enumerate(oms[t]):
                r = last.get((t, om, ells))
                if r is None:
                    ticks.append(f"Ωm {om:g}\nnot scored")
                    continue
                matched = r.get("kmax_ref", KMAX) * r["qiso"] < KMAX - 1e-9
                ticks.append(f"Ωm {om:g}\nq′ {r['qpar']:.2f}/{r['qper']:.2f}")
                new, old = r["fidM" if matched else "fid"]["sigma"], r["prod"]["sigma"]
                for j in range(4):
                    for col, val, dx in ((old_c, old[j], -0.03), (new_c, new[j], 0.03)):
                        x = i + offs[j] + dx
                        if not ylo <= val <= yhi:
                            y = yhi - 0.008 if val > yhi else ylo + 0.008
                            ax.plot(x, y, "^" if val > yhi else "v", ms=7, color=col, zorder=3)
                            ax.annotate(f"{val:.2f}", (x, y), xytext=(0, -12 if val > yhi else 6),
                                        textcoords="offset points", ha="center", fontsize=6.5,
                                        color=muted)
                            continue
                        hollow = matched and col == new_c
                        ax.plot(x, val, marks[j], ms=6.5, color="white" if hollow else col,
                                markeredgecolor=col, markeredgewidth=1.5 if hollow else 1.0,
                                zorder=3)
            ax.set_xticks(range(len(oms[t])), ticks, fontsize=7.5)
            ax.set_xlim(-0.6, len(oms[t]) - 0.4)
            ax.set_ylim(ylo, yhi)
            z = get_tracer_config(t, data_release="dr1")["z_eff"]
            ax.set_title(f"{t}  (z_eff {float(z):.2f})", fontsize=11)
            ax.grid(axis="y", color=band, lw=0.8, zorder=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        row_axes[0].set_ylabel(f"{rlab}\nσ / σ_reference (marginalized)", fontsize=9.5)
    h = [Line2D([], [], ls="", marker="o", ms=8, color=old_c,
                label="old: θ coordinates, fiducial kernels (covar_thetacoords)"),
         Line2D([], [], ls="", marker="o", ms=8, color=new_c,
                label="new: fiducial coordinates (covar)"),
         Line2D([], [], ls="", marker="o", ms=8, color="white", markeredgecolor=muted,
                label="new, k range matched to the reference"),
         *[Line2D([], [], ls="", marker=m, ms=7, color=muted, label=f"σ({n[6:]})")
           for m, n in zip(marks, _SIG)],
         Line2D([], [], ls="", marker="^", ms=7, color=muted, label="off scale (value written)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("ShapeFit fiducial coordinates against references rebuilt at θ; band ±2%\n"
                 "kernels and window from randoms placed at θ; σ and ρ of the mean labels' "
                 "quantities", fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(out, dpi=150, facecolor="#fcfcfb")
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _grid(tracers, omegas):
    for t in tracers:
        for om in (omegas if omegas else available_omegas(t)):
            yield t, float(om)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def grid_args(p, ells=False):
        p.add_argument("--tracers", nargs="+", default=TRACERS, choices=TRACERS)
        p.add_argument("--omega-m", nargs="+", type=float, default=None,
                       help="default: every Omega_m with reference kernels on disk")
        if ells:
            p.add_argument("--ells", nargs="+", choices=list(ELL_SETS), default=list(ELL_SETS),
                           help="multipole sets to score (default both)")

    p_score = sub.add_parser("score", help="score points against their references")
    grid_args(p_score, ells=True)
    p_score.add_argument("--out", type=Path, default=None,
                         help="JSON-lines results file, appended to "
                              "(default: <shapefit logs>/fid_frame_check.jsonl)")
    p_plot = sub.add_parser("plot", help="the old-vs-new figure from scored rows")
    p_plot.add_argument("--results", type=Path, default=None)
    p_plot.add_argument("--out", type=Path, default=None,
                        help="default: plots/shapefit_fid_coords_validation.png")
    grid_args(sub.add_parser("list", help="which reference inputs are on disk"))
    grid_args(sub.add_parser("build-window", help="window matrices with randoms placed at theta"))
    p_null = sub.add_parser("null", help="checks at the fiducial")
    p_null.add_argument("--tracers", nargs="+", default=["LRG2"], choices=TRACERS)
    args = ap.parse_args()

    if args.cmd == "null":
        return 0 if all([null_test(t) for t in args.tracers]) else 1

    if args.cmd == "plot":
        res = args.results or default_results_path()
        rows = [json.loads(line) for line in res.read_text().splitlines() if line.strip()]
        out = plot(rows, args.out or plots_dir() / "shapefit_fid_coords_validation.png")
        print(out)
        return 0

    if args.cmd == "list":
        print(f"{'tracer':<8}{'Omega_m':>8}{'q_iso':>7}{'q_par':>7}{'q_per':>7}  "
              f"{'window':<8}reference kernels")
        for t, om in _grid(args.tracers, args.omega_m):
            qiso, qpar, qper = dilation(t, om)
            path, _ = reference_kernels(t, om, qiso)
            win = "yes" if theta_window_path(t, om).exists() else "-"
            print(f"{t:<8}{om:>8.4f}{qiso:>7.3f}{qpar:>7.3f}{qper:>7.3f}  {win:<8}"
                  f"{path.name if path else '-'}")
        return 0

    if args.cmd == "build-window":
        for t, om in _grid(args.tracers, args.omega_m):
            p = theta_window_path(t, om)
            if p.exists():
                print(f"{t} Omega_m={om:.4f}: exists ({p.name})")
                continue
            print(f"{t} Omega_m={om:.4f}: building {p.name}", flush=True)
            build_theta_window(t, om)
        return 0

    out = args.out or default_results_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    for t, om in _grid(args.tracers, args.omega_m):
        for e in args.ells:
            try:
                row = score(t, om, ELL_SETS[e])
            except FileNotFoundError as exc:
                print(f"\n{t} Omega_m={om:.4f}: skipped -- {exc}")
                continue
            except fs.NonPositiveFisher as exc:
                print(f"\n{t} Omega_m={om:.4f} l={ELL_SETS[e]}: skipped -- a covariance is "
                      f"not positive definite ({str(exc).splitlines()[0][:90]})")
                continue
            except Exception as exc:  # one bad point should not end the sweep
                failed += 1
                print(f"\n{t} Omega_m={om:.4f} l={ELL_SETS[e]}: FAILED -- "
                      f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}")
                continue
            _print_row(row)
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
    print(f"\nrows appended to {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
