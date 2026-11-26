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

THE POINTS
----------
A point is Omega_m with fiducial everything else (`--omega-m`), or one of
bao's named w0/wa points (`--points`): T is a typical draw from the
DR1-tempered base_w_wa prior, A and B its 99.9th and ~99.99th percentile in
BGS q'_par (`bao_ffc.POINTS`). The q's are in Mpc/h, so for a flat cosmology
the geometry depends on Omega_m, w0 and wa only, and those points serve the
ShapeFit `base_w_wa` box as they do bao's.

THE ARMS
--------
Per (tracer, point), at the tracer's z_eff and DR1 N, all through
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
in theta's k. The reference keeps the bins whose center is inside that range;
its data vector starts at REF_KMIN, below 0.02, so the range's low end is there
when q'_iso > 1. Requiring whole bins inside, or starting at 0.02, drops the
largest scales the fid arm fits, which carry sigma(m)'s lever arm: at
q'_iso = 1.29 that alone makes sigma_ref(m) 10% too large. The bin edges still
differ by up to half a bin at each end, a percent-level effect. Where q'_iso < 1
the top of it is past 0.2, so a reference built to kmax 0.36 is used where one
exists (bao's builds serve for the tracers whose sample the two analyses
share). Otherwise the reference ends at 0.2 and cannot reach the top of the
range; `fidM` is the fid arm cut to what the reference can see
(bins of k_fid in [REF_KMIN, kmax_ref] q'_iso). The plot shows `fidM` where it differs
from `fid`.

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
- reference kernels: `thecov_kernels.py --omega-m OM [--w0 W0 --wa WA]`
  (hours per point), the same files `frozen_kernel_check.py` uses;
- the theta-placed window: `fid_frame_check.py build-window` (~90 s each),
  shared with bao's check (the window depends on the tracer's randoms only).
`list` shows what is on disk; `score` skips what is missing.

Usage (from shapefit/, emulator env):
    python fid_frame_check.py list
    python fid_frame_check.py null --tracers LRG2
    python fid_frame_check.py build-window --tracers LRG3 --omega-m 0.8
    python fid_frame_check.py score --tracers LRG2 --omega-m 0.2 0.5
    python fid_frame_check.py score --tracers BGS LRG2 --points T A B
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
# The reference's data vector starts here: the kernel grid's second bin (its
# first, at KERNEL_KMIN, is the one thecov miscounts), so it reaches 0.02 / q'
# for q' up to 1.33.
REF_KMIN = fkc.KERNEL_KMIN + DK
# A reference at q'_iso < 1 needs kernels past 0.2; bao's long builds end here.
KMAX_LONG = 0.36
# bao's Fourier fit range, the kmax of its builds at the w0/wa points.
KMAX_BAO = 0.3
# Tracers whose bao and ShapeFit samples are the same catalog (LRG3 is not:
# bao fits LRG3_ELG1).
_SAME_SAMPLE = ("BGS", "LRG1", "LRG2", "QSO")
# Finite differences against desilike's derivatives on the full range: far
# below the effects scored, which are percent-level.
FD_TOL = 5e-3
TRACERS = [t for t in fkc.TRACERS if t != "ELG2"]   # ShapeFit DR1 fits no ELG2
Point = bao_ffc.Point
# bao's flat w0/wa points; ShapeFit has no curved cosmology model.
NAMED_POINTS = {n: p for n, p in bao_ffc.POINTS.items() if p.w0 is not None and p.ok is None}
ELL_SETS = {"02": (0, 2), "024": (0, 2, 4)}
_SIG = fs.TARGET_NAMES[:4]
_RHO = fs.TARGET_NAMES[4:]


def _om_fid():
    return float(bao_core.FID_COSMOLOGY["Om"])


def _is_fiducial(pt):
    return (abs(pt.om - _om_fid()) < 1e-9
            and (pt.w0 is None or (pt.w0 == -1.0 and pt.wa == 0.0)))


def point_name(pt):
    """The row key: bao's name for a named point, else `Om<value>`."""
    for n, p in NAMED_POINTS.items():
        if p == pt:
            return n
    return f"Om{pt.om:g}" if pt.w0 is None else f"Om{pt.om:g}_w0{pt.w0:g}_wa{pt.wa:g}"


def _describe(pt):
    s = f"Omega_m={pt.om:.4f}"
    return s if pt.w0 is None else f"{point_name(pt)} ({s}, w0={pt.w0:.4f}, wa={pt.wa:.4f})"


# ---------------------------------------------------------------------------
# the reference's geometry
# ---------------------------------------------------------------------------
def reference_kernels(tracer, pt, qiso=1.0):
    """(path, kmax) of the reference kernels at this point, or (None, None).

    The reference needs kernels to 0.2 / q'_iso in theta's k: where q'_iso < 1
    that is past 0.2, so a long build is preferred, and a ShapeFit build to 0.2
    comes first otherwise. A kernel depends only on the tracer's randoms and
    its k grid, so bao's builds (to 0.3 or 0.36) serve wherever the two
    analyses use the same sample (`_SAME_SAMPLE`)."""
    for kmax in ((KMAX_LONG, KMAX_BAO, KMAX) if qiso < 1 else (KMAX, KMAX_BAO, KMAX_LONG)):
        if kmax * qiso < KMAX - 1e-9 and kmax != KMAX:
            continue
        dirs = ["shapefit"] + (["bao"] if kmax != KMAX and tracer in _SAME_SAMPLE else [])
        for analysis in dirs:
            std = thecov_kernel_path(tracer, 1.0, fkc.KERNEL_KMIN, analysis, kmax,
                                     omega_m=pt.om, w0=pt.w0, wa=pt.wa)
            for p in (std.with_name(std.stem + "_kmodes1000.npz"), std):
                if bao_ffc._kernels_complete(p):
                    return p, kmax
    return None, None


def available_points(tracer):
    """Points with reference kernels on disk for `tracer` at DR1 N: every
    Omega_m with a ShapeFit build to 0.2, then the named w0/wa points."""
    d = thecov_kernel_path(tracer, 1.0, fkc.KERNEL_KMIN, "shapefit", KMAX, omega_m=0.3).parent
    pat = re.compile(rf"kernels_{re.escape(tracer)}_n1\.0_kmin0\.01_kmax0\.2_om([\d.]+)\.npz$")
    oms = sorted(float(m.group(1)) for f in d.iterdir() if (m := pat.match(f.name)))
    named = [p for p in NAMED_POINTS.values()
             if reference_kernels(tracer, p, dilation(tracer, p)[0])[0] is not None]
    return [Point(om) for om in oms] + named


def theta_window_path(tracer, pt):
    return bao_ffc.theta_window_path(tracer, pt)


def build_theta_window(tracer, pt):
    return bao_ffc.build_theta_window(tracer, pt)


# ---------------------------------------------------------------------------
# the arms
# ---------------------------------------------------------------------------
def _sample(tracer, pt):
    """The omega-basis sample at the point: Omega_m set through omega_cdm at
    fiducial h (`fkc._sample_for`), w0 and wa as given."""
    s = fkc._sample_for(tracer, pt.om, 1.0)
    return s if pt.w0 is None else {**s, "w0": float(pt.w0), "wa": float(pt.wa)}


def _theta(tracer, pt):
    return sf_core._to_shapefit_cosmo_params(_sample(tracer, pt))


def dilation(tracer, pt):
    """(q'_iso, q'_par, q'_per) at the tracer's z_eff."""
    z = float(get_tracer_config(tracer, data_release="dr1")["z_eff"])
    cosmo = bao_core.get_cosmo(("DESI", dict(_theta(tracer, pt))))
    q = sf_core.fiducial_dilation(cosmo, z)
    qiso, qap = float(q["qiso"]), float(q["qap"])
    qper = qiso / qap ** (1 / 3)
    return qiso, qap * qper, qper


def _build(tracer, pt, coords, ells, extra=None, kmax=KMAX, kmin=None):
    """The production build at (tracer, point), observing `ells` up to `kmax`.
    The window matrix is read inside the call, so a `_theta_window` around it
    applies."""
    kmin = FIT_KMIN if kmin is None else kmin
    cfg = get_tracer_config(tracer, data_release="dr1")
    wmx._WM_CACHE.clear()
    kw = dict(tracer_bin=tracer, zrange=tuple(cfg["zrange"]), z_eff=float(cfg["z_eff"]),
              area=tracer_area(tracer, "dr1"), windowed_cov=True,
              wmatrix=wmx.fit_wmatrix(tracer, fit_kmin=kmin, kmax=kmax, projsout=tuple(ells)),
              coords=coords, ells=tuple(ells))
    if kmax != KMAX or kmin != FIT_KMIN:
        kw["klim_spec"] = (kmin, kmax, DK)
    sample = _sample(tracer, pt)
    with fkc._spy(extra or {}) as cap:
        info = fs.build_prod_likelihood(sample, **kw)
    if "C" not in cap:
        raise RuntimeError(f"{tracer}: the windowed covariance never ran")
    return info


def reference_info(tracer, pt, ells, qiso):
    kernels, kmax = reference_kernels(tracer, pt, qiso)
    with bao_ffc._kernel_file(kernels), bao_ffc._theta_window(tracer, pt, None):
        # `cosmo` is theta's full cosmology, w0/wa included, so the J(z) that
        # puts the catalog density in the kernel's frame is the kernel's own.
        extra = {} if _is_fiducial(pt) else dict(
            cosmo=bao_core.get_cosmo(("DESI", dict(_theta(tracer, pt)))),
            true_omega_m=float(pt.om),
            **({} if pt.w0 is None else dict(true_w0=float(pt.w0), true_wa=float(pt.wa))))
        info = _build(tracer, pt, "theta", ells, extra, kmax=kmax, kmin=REF_KMIN)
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
def _missing(tracer, pt, qiso=1.0):
    if reference_kernels(tracer, pt, qiso)[0] is None:
        return f"no reference kernels for {tracer} at {_describe(pt)}"
    if not _is_fiducial(pt) and not theta_window_path(tracer, pt).exists():
        how = (f"--points {point_name(pt)}" if point_name(pt) in NAMED_POINTS
               else f"--omega-m {pt.om:g}")
        return (f"no theta window for {tracer} at {_describe(pt)}: run "
                f"build-window --tracers {tracer} {how}")
    return None


def score(tracer, pt, ells=(0, 2, 4)):
    """One (tracer, point, ells) row: each arm's sigma / sigma_ref, rho - rho_ref
    and target-space D_J against the reference."""
    qiso, qpar, qper = dilation(tracer, pt)
    why = _missing(tracer, pt, qiso)
    if why:
        raise FileNotFoundError(why)

    ref, kernels, kmax_ref = reference_info(tracer, pt, ells, qiso)
    fid = _build(tracer, pt, "fiducial", ells)
    prod = _build(tracer, pt, "theta", ells)
    pr, pf, pp = pieces(ref), pieces(fid), pieces(prod)

    sel_ref = (pr[5] >= FIT_KMIN / qiso) & (pr[5] <= KMAX / qiso)
    # fid's bins inside what the reference can reach, in fiducial-unit k
    lo, hi = max(FIT_KMIN, (REF_KMIN + DK / 2) * qiso), min(KMAX, kmax_ref * qiso)
    sel_fidM = (pf[5] >= lo) & (pf[5] <= hi)
    t_ref = targets(ref, pr, sel_ref)
    arms = {"fid": targets(fid, pf, np.ones(pf[5].size, bool)),
            "fidM": targets(fid, pf, sel_fidM),
            "prod": targets(prod, pp, np.ones(pp[5].size, bool))}
    row = {"tracer": tracer, "point": point_name(pt), "om": float(pt.om),
           "w0": pt.w0, "wa": pt.wa, "ells": list(ells),
           "qiso": qiso, "qpar": qpar, "qper": qper, "kernels": kernels.name, "kmax_ref": kmax_ref,
           "ref_bins": int(sel_ref.sum()), "fidM_bins": int(sel_fidM.sum()),
           "matched": bool(sel_fidM.sum() < pf[5].size),
           "bins": int(pf[5].size),
           "fd": max(_fd_check(ref, pr), _fd_check(fid, pf)),
           "ref": {n: float(t_ref[n]) for n in fs.TARGET_NAMES}}
    for a, t in arms.items():
        row[a] = _compare(t, t_ref)
    return row


def _print_row(r):
    print(f"\n{r['tracer']} {_describe(_row_point(r))} l={tuple(r['ells'])}  "
          f"q'_iso {r['qiso']:.4f} (par {r['qpar']:.4f}, per {r['qper']:.4f})  "
          f"ref bins {r['ref_bins']}/{r['bins']}, fidM bins {r['fidM_bins']}  "
          f"fd {r['fd']:.1e}", flush=True)
    print(f"  {'arm':<5} sigma/ref (" + ", ".join(n[6:] for n in _SIG)
          + ")            max|drho|  D_J tgt")
    for a in ("fid", "fidM", "prod"):
        m = r[a]
        print(f"  {a:<5} " + "  ".join(f"{x:.4f}" for x in m["sigma"])
              + f"   {max(abs(x) for x in m['drho']):.4f}    {m['dj_tgt']:.4f}", flush=True)


def _row_point(r):
    return Point(r["om"], r.get("w0"), r.get("wa"))


def default_results_path():
    return Path(logs_dir("shapefit")) / "fid_frame_check.jsonl"


def null_test(tracer):
    """At the fiducial: the finite-difference Fisher reproduces desilike's
    (within FD_TOL) and the fid arm equals production (within 1e-4; the mean
    map's DESI fiducial differs from the explicit one at ~1e-6). Returns
    True when both hold."""
    pt = Point(_om_fid())
    ok = True
    for ells in ELL_SETS.values():
        fid = _build(tracer, pt, "fiducial", ells)
        prod = _build(tracer, pt, "theta", ells)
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

    def key(r):
        return r.get("point") or point_name(Point(round(r["om"], 4)))

    def order(r):  # Omega_m points by Omega_m, then the named points in bao's order
        n = key(r)
        return (1, list(NAMED_POINTS).index(n)) if n in NAMED_POINTS else (0, r["om"])

    last = {(r["tracer"], key(r), tuple(r["ells"])): r for r in rows}
    tracers = [t for t in TRACERS if any(k[0] == t for k in last)]
    old_c, new_c, ink, muted, band = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e6e5e0"
    marks = ("o", "s", "D", "P")
    offs = (-0.21, -0.07, 0.07, 0.21)
    ylo, yhi = 0.70, 1.30
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "text.color": ink})
    first = {}
    for r in sorted(last.values(), key=order):
        first.setdefault((r["tracer"], key(r)), r)
    oms = {t: [k[1] for k in first if k[0] == t] for t in tracers}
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
            for i, name in enumerate(oms[t]):
                any_r = first[(t, name)]
                lab = (f"{name}: Ωm {any_r['om']:.2f}\nw0 {any_r['w0']:.2f} wa {any_r['wa']:.2f}"
                       if any_r.get("w0") is not None else f"Ωm {any_r['om']:g}")
                r = last.get((t, name, ells))
                if r is None:
                    ticks.append(f"{lab}\nnot scored")
                    continue
                matched = r.get("matched", r.get("kmax_ref", KMAX) * r["qiso"] < KMAX - 1e-9)
                ticks.append(f"{lab}\nq′ {r['qpar']:.2f}/{r['qper']:.2f}")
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
def _grid(tracers, omegas, points):
    for t in tracers:
        if omegas is None and points is None:
            yield from ((t, pt) for pt in available_points(t))
            continue
        yield from ((t, Point(float(om))) for om in (omegas or ()))
        yield from ((t, NAMED_POINTS[n]) for n in (points or ()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def grid_args(p, ells=False):
        p.add_argument("--tracers", nargs="+", default=TRACERS, choices=TRACERS)
        p.add_argument("--omega-m", nargs="+", type=float, default=None,
                       help="Omega_m points, fiducial otherwise")
        p.add_argument("--points", nargs="+", choices=list(NAMED_POINTS), default=None,
                       help="bao's named w0/wa points (default, with neither flag: "
                            "every point with reference kernels on disk)")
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
        print(f"{'tracer':<8}{'point':<8}{'Omega_m':>8}{'q_iso':>7}{'q_par':>7}{'q_per':>7}  "
              f"{'window':<8}reference kernels")
        for t, pt in _grid(args.tracers, args.omega_m, args.points):
            qiso, qpar, qper = dilation(t, pt)
            path, _ = reference_kernels(t, pt, qiso)
            win = "yes" if theta_window_path(t, pt).exists() else "-"
            print(f"{t:<8}{point_name(pt)[:8]:<8}{pt.om:>8.4f}{qiso:>7.3f}{qpar:>7.3f}"
                  f"{qper:>7.3f}  {win:<8}{path.name if path else '-'}")
        return 0

    if args.cmd == "build-window":
        for t, pt in _grid(args.tracers, args.omega_m, args.points):
            p = theta_window_path(t, pt)
            if p.exists():
                print(f"{t} {_describe(pt)}: exists ({p.name})")
                continue
            print(f"{t} {_describe(pt)}: building {p.name}", flush=True)
            build_theta_window(t, pt)
        return 0

    out = args.out or default_results_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    for t, pt in _grid(args.tracers, args.omega_m, args.points):
        for e in args.ells:
            try:
                row = score(t, pt, ELL_SETS[e])
            except FileNotFoundError as exc:
                print(f"\n{t} {_describe(pt)}: skipped -- {exc}")
                continue
            except fs.NonPositiveFisher as exc:
                print(f"\n{t} {_describe(pt)} l={ELL_SETS[e]}: skipped -- a covariance is "
                      f"not positive definite ({str(exc).splitlines()[0][:90]})")
                continue
            except Exception as exc:  # one bad point should not end the sweep
                failed += 1
                print(f"\n{t} {_describe(pt)} l={ELL_SETS[e]}: FAILED -- "
                      f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}")
                continue
            _print_row(row)
            with open(out, "a") as fh:
                fh.write(json.dumps(row) + "\n")
    print(f"\nrows appended to {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
