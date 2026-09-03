#!/usr/bin/env python
"""Plot the frozen-kernel scaling error across tracers, Omega_m and targets.

Two figures, because the summary and the per-target views answer different
questions and S152 showed they can disagree:

  --figure summary   3 panels vs Omega_m, one line per tracer:
                       D_J on the DATA covariance   -- "is this the same covariance"
                       D_J on the TARGET covariance -- what the LABELS carry
                       max|sigma_arm/sigma_true - 1| -- the units the labels are in
                     The two D_J panels can rank `frozen` and `frozen+full`
                     OPPOSITELY (S152), which is the point of showing both.

  --figure targets   one panel per tracer, SIGNED error of every emulator
                     target it carries -- sigma(DH/rd), sigma(DM/rd), rho for
                     anisotropic bins; sigma(DV/rd) for qiso. Signed because the
                     direction is information the |.| summaries throw away: on
                     the BAO grid every tracer crosses zero at the fiducial and
                     changes sign through it.

Results are cached per (tracer, Omega_m) in JSON, so restyling costs nothing and
a rerun only computes points it has not seen. `--refresh` recomputes anyway.

Points with no true kernel, or a PARTIAL one, are skipped with a note rather
than aborting the sweep -- `frozen_kernel_check.main` aborts, which is wrong for
a plot that should show whatever exists.

Usage (from bao/, emulator env):
    python plot_frozen_kernel.py --collect --omega-m 0.20 0.50 0.65 0.80 0.95
    python plot_frozen_kernel.py --figure summary
    python plot_frozen_kernel.py --figure targets
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import core                       # noqa: E402  (before h5py-importing modules)
import numpy as np                # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402
import windowed_cov as wc         # noqa: E402
import frozen_kernel_check as fkc # noqa: E402
from util import plots_dir, thecov_kernel_path  # noqa: E402

CACHE = Path(__file__).resolve().parent / "frozen_kernel_scan.json"
OM_FID = float(core.FID_COSMOLOGY["Om"])
ARMS = ("frozen", "frozen+full")
# Colour by tracer, consistent across both figures.
COLORS = {"BGS": "tab:green", "LRG1": "tab:blue", "LRG2": "tab:red",
          "LRG3_ELG1": "tab:orange", "ELG2": "tab:purple", "QSO": "tab:brown"}
NBARP0 = {"BGS": 2.37, "LRG1": 3.88, "LRG2": 3.67, "LRG3_ELG1": 2.76,
          "ELG2": 0.593, "QSO": 0.165}


def _load() -> dict:
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def _save(d: dict) -> None:
    CACHE.write_text(json.dumps(d, indent=1, sort_keys=True))


def collect(tracers, omegas, refresh=False):
    """Run the arms at each point and cache the numbers the figures need."""
    data = _load()
    for t in tracers:
        for om in omegas:
            key = f"{t}@{om:.4f}"
            if key in data and not refresh:
                print(f"  {key}: cached")
                continue
            p = thecov_kernel_path(t, 1.0, fkc.KERNEL_KMIN, "bao", fkc.KMAX_COV,
                                   omega_m=om)
            if not p.exists():
                print(f"  {key}: no true kernel -- skipped")
                continue
            try:
                res = fkc.compare(t, om)
            except Exception as exc:
                # A PARTIAL kernel raises here. Skip the point, keep the sweep.
                print(f"  {key}: SKIPPED -- {str(exc).splitlines()[0][:90]}")
                continue
            tr = res["true"]
            rec = {"tracer": t, "omega_m": om,
                   "iso": bool(core.is_iso_tracer_bin(t, "dr1")),
                   "sigma_true": [None if not np.isfinite(v) else float(v)
                                  for v in tr["sigma"]],
                   "rho_true": (None if not np.isfinite(tr["rho"])
                                else float(tr["rho"]))}
            for a in ARMS:
                rec[a] = {
                    "dj_data": fkc.jeffreys(res[a]["C"], tr["C"]),
                    "dj_tgt": fkc.jeffreys(res[a]["Ctgt"], tr["Ctgt"]),
                    "sigma": [None if not np.isfinite(v) else float(v)
                              for v in res[a]["sigma"]],
                    "rho": (None if not np.isfinite(res[a]["rho"])
                            else float(res[a]["rho"])),
                }
            data[key] = rec
            _save(data)
            print(f"  {key}: done  (D_J tgt frozen {rec['frozen']['dj_tgt']:.5f})")
            # The geometry cache holds a multi-GB pickle per (tracer, Omega_m).
            # Without this a full sweep accumulates every one of them.
            wc.clear_cache()
    return data


def collect_density(tracers, n_factors, refresh=False):
    """The DENSITY axis: production's block rescale vs kernels BUILT at that n.

    Structurally different from the cosmology sweep and worth stating. Here BOTH
    arms sit at the FIDUCIAL cosmology, so the geometry is identical and the only
    difference is how the design density was reached:

      rescaled : fiducial n=1.0 kernels, blocks 9-13 x r, block 14 x r^2  <- production
      built    : kernels built AT this density (frame_fixed=False)        <- ground truth

    So this isolates S122's block algebra, where the cosmology sweep isolates the
    frozen geometry. shapefit/S157 measured it at 0.8-3.0% in sigma; the BAO grid
    has no off-density kernels at all, which is what joblist_bao_density.tsv is
    for. Points without one are skipped.
    """
    data = _load()
    for t in tracers:
        for nf in n_factors:
            key = f"{t}@n{nf:g}"
            if key in data and not refresh:
                print(f"  {key}: cached")
                continue
            if not thecov_kernel_path(t, nf, fkc.KERNEL_KMIN, "bao",
                                      fkc.KMAX_COV).exists():
                print(f"  {key}: no kernel built at this density -- skipped")
                continue
            try:
                out = {}
                for arm, extra in (("rescaled", dict()),
                                   ("built", dict(frame_fixed=False))):
                    C, sig, rho, pk, Ct = fkc.run_arm(t, OM_FID, extra,
                                                      n_factor=nf)
                    out[arm] = dict(C=C, sigma=sig, rho=rho, Ctgt=Ct)
                # The two must NOT be identical: that would mean frame_fixed
                # never reached thecov and we scored the rescale against itself.
                if np.array_equal(out["rescaled"]["C"], out["built"]["C"]):
                    raise RuntimeError("rescaled and built covariances are "
                                       "IDENTICAL -- frame_fixed did not reach "
                                       "thecov")
            except Exception as exc:
                print(f"  {key}: SKIPPED -- {str(exc).splitlines()[0][:90]}")
                continue
            b = out["built"]
            data[key] = {
                "tracer": t, "n_factor": nf,
                "iso": bool(core.is_iso_tracer_bin(t, "dr1")),
                "sigma_true": [None if not np.isfinite(v) else float(v)
                               for v in b["sigma"]],
                "rho_true": (None if not np.isfinite(b["rho"])
                             else float(b["rho"])),
                "rescaled": {
                    "dj_data": fkc.jeffreys(out["rescaled"]["C"], b["C"]),
                    "dj_tgt": fkc.jeffreys(out["rescaled"]["Ctgt"], b["Ctgt"]),
                    "sigma": [None if not np.isfinite(v) else float(v)
                              for v in out["rescaled"]["sigma"]],
                    "rho": (None if not np.isfinite(out["rescaled"]["rho"])
                            else float(out["rescaled"]["rho"])),
                },
            }
            _save(data)
            print(f"  {key}: done  (D_J tgt {data[key]['rescaled']['dj_tgt']:.5f})")
            wc.clear_cache()
    return data


def figure_density(data, out, mode="relative"):
    """Per-tracer targets vs n_factor: production's rescale against ground truth."""
    rel = (mode == "relative")
    pts_by_t = {}
    for r in data.values():
        if "n_factor" in r:
            pts_by_t.setdefault(r["tracer"], []).append(r)
    tracers = [t for t in COLORS if t in pts_by_t]
    if not tracers:
        print("no density points cached -- submit joblist_bao_density.tsv first")
        return
    ncol = min(3, len(tracers))
    nrow = int(np.ceil(len(tracers) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.6 * nrow),
                             squeeze=False)
    lbl = ("$\\sigma(D_H/r_d)$", "$\\sigma(D_M/r_d)$", "$\\sigma(D_V/r_d)$")
    col = ("tab:pink", "tab:green", "tab:cyan")
    for ax, t in zip(axes.ravel(), tracers):
        pts = sorted(pts_by_t[t], key=lambda r: r["n_factor"])
        # n_factor = 1 is the identity: the kernels on disk ARE the reference.
        nf = sorted({1.0} | {p["n_factor"] for p in pts})
        def _y(get):
            d = {p["n_factor"]: get(p) for p in pts}
            d[1.0] = 0.0
            return [d[x] for x in nf]
        chans, has_rho = _channels(pts[0])
        for i in chans:
            if pts[0]["sigma_true"][i] is None:
                continue
            ax.plot(nf, _y(lambda p, i=i: (p["rescaled"]["sigma"][i] / p["sigma_true"][i] - 1.0)
                           if rel else (p["rescaled"]["sigma"][i] - p["sigma_true"][i])),
                    color=col[i], ls="-", marker="o", ms=6, lw=1.6, label=lbl[i])
        if has_rho and pts[0]["rho_true"] is not None:
            ax.plot(nf, _y(lambda p: (p["rescaled"]["rho"] / p["rho_true"] - 1.0)
                           if rel else (p["rescaled"]["rho"] - p["rho_true"])),
                    color="tab:orange", ls="-", marker="o", ms=6, lw=1.6,
                    label="$\\rho(D_H, D_M)$")
        ax.axhline(0, c="0.4", lw=1)
        ax.axvline(1.0, ls=":", c="0.4", lw=1)
        ax.set_title(f"{t}    $\\bar nP_0$ = {NBARP0[t]:g}", fontsize=11)
        ax.set_xlabel("$n_{\\rm factor}$  (design density / DR1)")
        ax.set_ylabel("rescaled / built $-$ 1" if rel else "rescaled $-$ built")
        ax.yaxis.set_major_formatter(
            (lambda v, _: f"{v:+.0%}") if rel else (lambda v, _: f"{v:+.3f}"))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    for ax in axes.ravel()[len(tracers):]:
        ax.axis("off")
    fig.suptitle("DENSITY axis: S122's block rescale against kernels BUILT at "
                 "that density\nfiducial cosmology on both sides, so this "
                 "isolates the rescale — "
                 + ("relative" if rel else "absolute") + " signed error",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def _channels(rec):
    """Which of (DH, DM, DV) this bin actually carries, and whether rho is real.

    `_cov_to_sigma_triplet` returns three FINITE numbers for every tracer, but a
    qiso bin is rank-1 in (DH, DM) by construction -- one dilation scales both --
    so its DH, DM and rho are degenerate rather than measured. Plotting them
    invents three curves out of one degree of freedom. The harness already knows
    this (`_target_cov` uses the 1x1 in sigma_DV for qiso); the figures have to
    as well.
    """
    iso = rec.get("iso")
    if iso is None:                      # records cached before this existed
        iso = bool(core.is_iso_tracer_bin(rec["tracer"], "dr1"))
    return ((2,), False) if iso else ((0, 1), True)


def _sigma_err(rec, arm):
    """max |sigma_arm/sigma_true - 1| over the channels this bin carries."""
    chans, _ = _channels(rec)
    errs = [abs(rec[arm]["sigma"][i] / rec["sigma_true"][i] - 1.0)
            for i in chans
            if rec[arm]["sigma"][i] is not None
            and rec["sigma_true"][i] not in (None, 0.0)]
    return max(errs) if errs else np.nan


def _series(data, tracer):
    """Cached points for one tracer, sorted in Omega_m, fiducial inserted."""
    pts = sorted((r for r in data.values()
                  if r["tracer"] == tracer and "omega_m" in r),
                 key=lambda r: r["omega_m"])
    return pts


def figure_summary(data, out):
    # 2x2 rather than 1x4: four panels in a row are squat enough that the
    # symlog structure near the fiducial is unreadable.
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
    titles = [
        "$D_J$   DATA covariance  $C[P_\\ell(k)]$\n"
        "112$\\times$112 (LRG) $\\cdot$ 56$\\times$56 (BGS)",
        "$D_J$   TARGET covariance\n"
        "2$\\times$2 in ($\\sigma_{DH}$, $\\sigma_{DM}$, $\\rho$) $\\cdot$ 1$\\times$1 for BGS",
        "max$|\\sigma_{\\rm arm}/\\sigma_{\\rm true}-1|$\nthe units the labels are in",
        # rho is bounded in [-1, 1], so its ABSOLUTE shift is comparable across
        # tracers in a way a ratio is not -- a 1% shift on rho=-0.02 and on
        # rho=-0.55 are not the same error. Signed, because the sign is
        # information the max|.| panels discard by construction.
        "$\\rho_{\\rm arm} - \\rho_{\\rm true}$   (signed, absolute)\n"
        "anisotropic bins only — $\\rho$ is bounded, so this compares across tracers",
    ]
    for ax, ti in zip(axes, titles):
        ax.set_title(ti, fontsize=11)
        ax.axvline(OM_FID, ls=":", c="0.4", lw=1)
        ax.set_xlabel("$\\Omega_m$")
        ax.grid(alpha=0.3)
    for t, c in COLORS.items():
        pts = _series(data, t)
        if not pts:
            continue
        om = [OM_FID] + [p["omega_m"] for p in pts]
        for arm, ls, mk, fill in (("frozen", "-", "o", True),
                                  ("frozen+full", "--", "s", False)):
            kw = dict(color=c, ls=ls, marker=mk, ms=6,
                      mfc=(c if fill else "none"), lw=1.6)
            axes[0].plot(om, [0.0] + [p[arm]["dj_data"] for p in pts], **kw)
            axes[1].plot(om, [0.0] + [p[arm]["dj_tgt"] for p in pts], **kw)
            axes[2].plot(om, [0.0] + [_sigma_err(p, arm) for p in pts], **kw)
            if _channels(pts[0])[1] and pts[0]["rho_true"] is not None:
                axes[3].plot(om, [0.0] + [p[arm]["rho"] - p["rho_true"]
                                          for p in pts], **kw)
    axes[0].set_yscale("symlog", linthresh=1e-2)
    axes[1].set_yscale("symlog", linthresh=1e-5)
    axes[2].axhline(0.05, ls="-.", c="0.3", lw=1)
    axes[2].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[3].axhline(0.0, c="0.4", lw=1)
    handles = [plt.Line2D([], [], color=c, marker="o", ls="-",
                          label=f"{t}   $\\bar nP_0$={NBARP0[t]:g}")
               for t, c in COLORS.items() if _series(data, t)]
    handles += [plt.Line2D([], [], color="0.35", marker="o", ls="-",
                           label="frozen  (production)"),
                plt.Line2D([], [], color="0.35", marker="s", mfc="none", ls="--",
                           label="frozen + full correction")]
    axes[0].legend(handles=handles, fontsize=8.5, loc="upper left")
    fig.suptitle(
        "Frozen fiducial kernels vs kernels built at the sampled $\\Omega_m$"
        f"  (BAO grid, $k_{{\\rm max}}$ = {fkc.KMAX_COV:.2f})\n"
        "the SAME metric on the two covariances can rank the two configurations "
        "OPPOSITELY — the middle and right panels are what the labels carry",
        fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def figure_targets(data, out, mode="relative"):
    """mode='relative' plots arm/true - 1; mode='absolute' plots arm - true.

    Both are worth having and they answer different questions. Relative is
    comparable across targets and tracers. Absolute is what a bounded target
    like rho actually cares about -- a 1% shift on rho = -0.02 and on
    rho = -0.55 are wildly different errors, and only the absolute view says so.
    """
    rel = (mode == "relative")
    tracers = [t for t in COLORS if _series(data, t)]
    ncol = min(3, len(tracers))
    nrow = int(np.ceil(len(tracers) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 4.6 * nrow),
                             squeeze=False)
    lbl = ("$\\sigma(D_H/r_d)$", "$\\sigma(D_M/r_d)$", "$\\sigma(D_V/r_d)$")
    col = ("tab:pink", "tab:green", "tab:cyan")
    for ax, t in zip(axes.ravel(), tracers):
        pts = _series(data, t)
        om = [OM_FID] + [p["omega_m"] for p in pts]
        chans, has_rho = _channels(pts[0])
        for i in chans:
            if pts[0]["sigma_true"][i] is None:
                continue
            for arm, ls, mk, fill in (("frozen", "-", "o", True),
                                      ("frozen+full", "--", "s", False)):
                y = [0.0] + [(p[arm]["sigma"][i] / p["sigma_true"][i] - 1.0)
                             if rel else
                             (p[arm]["sigma"][i] - p["sigma_true"][i])
                             for p in pts]
                ax.plot(om, y, color=col[i], ls=ls, marker=mk, ms=6,
                        mfc=(col[i] if fill else "none"), lw=1.6,
                        label=lbl[i] if arm == "frozen" else None)
        if has_rho and pts[0]["rho_true"] is not None:
            for arm, ls, mk, fill in (("frozen", "-", "o", True),
                                      ("frozen+full", "--", "s", False)):
                y = [0.0] + [(p[arm]["rho"] / p["rho_true"] - 1.0) if rel
                             else (p[arm]["rho"] - p["rho_true"])
                             for p in pts]
                ax.plot(om, y, color="tab:orange", ls=ls, marker=mk, ms=6,
                        mfc=("tab:orange" if fill else "none"), lw=1.6,
                        label="$\\rho(D_H, D_M)$" if arm == "frozen" else None)
        ax.axhline(0, c="0.4", lw=1)
        ax.axvline(OM_FID, ls=":", c="0.4", lw=1)
        ax.set_title(f"{t}    $\\bar nP_0$ = {NBARP0[t]:g}", fontsize=11)
        ax.set_xlabel("$\\Omega_m$")
        ax.set_ylabel("target$_{\\rm arm}$ / target$_{\\rm true}$ $-$ 1" if rel
                      else "target$_{\\rm arm}$ $-$ target$_{\\rm true}$")
        if rel:
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0%}")
        else:
            ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.3f}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    for ax in axes.ravel()[len(tracers):]:
        ax.axis("off")
    fig.suptitle("Each emulator target, SIGNED "
                 + ("RELATIVE" if rel else "ABSOLUTE")
                 + " error against true-$\\Omega_m$ kernels\n"
                 "solid = frozen (production), open = frozen + full correction",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracers", nargs="+", default=fkc.TRACERS,
                    choices=fkc.TRACERS)
    ap.add_argument("--omega-m", nargs="+", type=float,
                    default=[0.20, 0.50, 0.65, 0.80, 0.95])
    ap.add_argument("--axis", choices=["cosmology", "density"],
                    default="cosmology",
                    help="which sweep --collect runs. 'density' varies "
                         "n_factor at the FIDUCIAL cosmology and needs kernels "
                         "built at those densities (joblist_bao_density.tsv).")
    ap.add_argument("--n-factors", nargs="+", type=float,
                    default=[0.35, 0.45, 1.35, 1.5, 1.6],
                    help="density sweep points; each tracer only uses the ones "
                         "it has kernels for.")
    ap.add_argument("--collect", action="store_true",
                    help="run the arms and cache; without it, plot the cache")
    ap.add_argument("--refresh", action="store_true",
                    help="recompute cached points too")
    ap.add_argument("--figure",
                    choices=["summary", "targets", "targets-abs",
                             "density", "all"],
                    default="all")
    a = ap.parse_args()

    if a.collect:
        data = (collect_density(a.tracers, a.n_factors, a.refresh)
                if a.axis == "density"
                else collect(a.tracers, a.omega_m, a.refresh))
    else:
        data = _load()
    if not data:
        print("no cached points -- run with --collect first")
        return 1
    d = plots_dir()
    d.mkdir(parents=True, exist_ok=True)
    if a.figure in ("summary", "all"):
        figure_summary(data, d / "bao_frozen_kernel_summary.png")
    if a.figure in ("targets", "all"):
        figure_targets(data, d / "bao_frozen_kernel_targets.png", "relative")
    if a.figure in ("targets-abs", "all"):
        figure_targets(data, d / "bao_frozen_kernel_targets_abs.png", "absolute")
    if a.figure in ("density", "all") and any("n_factor" in r for r in data.values()):
        figure_density(data, d / "bao_density_rescale_targets.png", "relative")
        figure_density(data, d / "bao_density_rescale_targets_abs.png", "absolute")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
