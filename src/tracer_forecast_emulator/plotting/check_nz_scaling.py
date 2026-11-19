"""σ/ρ vs N_tracers at the DESI fiducial, via the real emulator generator path.

Replaces the analysis-local one-offs (`bao/plot_nz_cov_scaling.py`,
`shapefit/plot_ntracers_dependence.py`'s fiducial arm) with one CLI that cannot
drift from what training / eval score against: every point is
``util.get_pipeline(analysis, quantity, tracer).ground_truth_fn(sample)`` at
``util.fiducial_sample(analysis)`` with only ``N_tracers`` swept.

Spaces map to the training-data quantity segment:

  bao       config | fourier | fourier_thetacoords | covar
            (config = Grieb ξ; fourier = windowed thecov in DESI's fiducial
             coordinates, the label default; fourier_thetacoords = the same in
             θ coordinates; covar = unwindowed P(k))
  shapefit  fourier | covar
            (both resolve to quantity ``covar``; the generator's windowed default.
             shapefit has no config-space arm.)

x is N / N_DR1 (``util.ntracers``) so every tracer shares one axis and the DR1
anchor sits at 1. The N grid is ``geomspace`` over each tracer's
``ntracers_range`` box (``--n-extend`` widens it past the box).

Two layouts:

  grid  (default)  one panel per tracer, every σ component, absolute σ.
  talk             one panel per analysis, ONE representative σ per tracer
                   (``--bao-sigma`` / ``--shapefit-sigma``), all tracers on one
                   log-log axis, normalised to the live σ at N_DR1 unless
                   ``--absolute``. ``--analysis`` may name both analyses.

Opt-in overlays (both layouts): ``--desi`` (DESI DR1 stat-only σ at x = 1, from
each tree's ``desi_reference``), ``--emulator`` (a trained checkpoint set over
the same sweep, unscaled through its ``scale_expressions``), ``--shade-box``
(each tracer's training N box; always on in the talk layout).

Each sweep is saved to ``--cache-dir`` ($SCRATCH/check_nz_scaling_cache) and
re-read on the next call with the same N rows, so restyling a figure reruns no
forecasts; ``--refresh`` recomputes after a pipeline change.

Usage (emulator env, LD_LIBRARY_PATH set — see plotting/README.md):

    python plotting/check_nz_scaling.py --analysis bao --space fourier
    python plotting/check_nz_scaling.py --analysis bao --space config --tracers LRG2
    python plotting/check_nz_scaling.py --analysis shapefit --space fourier --n-points 9
    python plotting/check_nz_scaling.py --layout talk --analysis bao shapefit \
        --space bao=config shapefit=fourier --desi --workers 16
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.ticker as mticker
import matplotlib.transforms as mtransforms
import numpy as np

from tracer_forecast_emulator.util import (  # noqa: E402
    TRACER_COLORS,
    _scratch_root,
    decode_and_unscale,
    desi_dr1_stat_sigmas,
    fiducial_sample,
    get_pipeline,
    load_model,
    ntracers,
    ntracers_range,
    standardize_emulator_inputs,
    plots_dir,
    sigma_dv_over_rd,
    subset_tag,
    tracers_for,
)
from tracer_forecast_emulator.plotting.conventions import LW_DESI, MARKER_DESI, MS_DESI, Z_DESI  # noqa: E402

DISPLAY = {"LRG3_ELG1": "LRG3+ELG1", "Lya_QSO": "Lya QSO"}

# Opt-in via --matched-ylim: shared y ranges so bao config vs fourier panels
# line up for a visual comparison (not the default autoscale).
_MATCHED_YLIM = {
    "BGS": (0.0, 0.3),
    "LRG1": (0.0, 1.1),
    "LRG2": (0.0, 0.8),
    "LRG3_ELG1": (0.0, 0.5),
    "ELG2": (0.1, 1.2),
    "QSO": (0.2, 1.5),
}

# Component colours for bao σ panels (same as bao/plot_nz_cov_scaling.py).
_SIGMA_COLOR = {
    "sigma_DH_over_rd": "tab:blue",
    "sigma_DM_over_rd": "tab:orange",
    "sigma_DV_over_rd": "tab:green",
    "sigma_qiso": "tab:blue",
    "sigma_qap": "tab:orange",
    "sigma_f_sigmar": "tab:green",
    "sigma_m": "tab:red",
}
_SIGMA_LABEL = {
    "sigma_DH_over_rd": r"$\sigma(D_H/r_d)$",
    "sigma_DM_over_rd": r"$\sigma(D_M/r_d)$",
    "sigma_DV_over_rd": r"$\sigma(D_V/r_d)$",
    "sigma_qiso": r"$\sigma(q_{\rm iso})$",
    "sigma_qap": r"$\sigma(q_{\rm AP})$",
    "sigma_f_sigmar": r"$\sigma(f\sigma_r)$",
    "sigma_m": r"$\sigma(m)$",
}


# Emulator overlay, both layouts: a dashed line through open squares at the
# sweep's N rows. The squares keep it legible where it sits on the forecast,
# and tell it apart from the grid layout's dashed 1/N guide.
_EMU_STYLE = dict(lw=1.3, ls="--", marker="s", ms=4.5, mfc="none", mew=1.1)


def _label(tracer: str) -> str:
    return DISPLAY.get(tracer, tracer)


def resolve_quantity(analysis: str, space: str) -> str:
    """Map CLI ``--space`` onto ``get_pipeline``'s quantity name."""
    space = space.strip().lower()
    if analysis == "bao":
        if space not in ("config", "fourier", "fourier_thetacoords", "covar"):
            raise ValueError(
                f"bao --space must be config|fourier|fourier_thetacoords|covar; got {space!r}"
            )
        return space
    if analysis == "shapefit":
        if space == "config":
            raise ValueError(
                "shapefit has no config-space forecast; use --space fourier "
                "(or covar — both resolve to the windowed covar generator)."
            )
        if space in ("fourier", "covar"):
            return "covar"
        raise ValueError(
            f"shapefit --space must be fourier|covar; got {space!r}"
        )
    raise ValueError(f"Unknown analysis: {analysis!r}")


# Bookkeeping the generators return beside the targets: bao's fiducial D/r_d
# (for σ(D_V) from the 2×2) and shapefit's f_sigmar_fid (for DESI's fractional
# σ(f σ_s8)). Kept per point because z_eff, and so all of them, moves with N.
_EXTRA_KEYS = ("DH_over_rd_fid", "DM_over_rd_fid", "DV_over_rd_fid",
               "z_eff", "f_sigmar_fid")


def _eval_point(task):
    """(analysis, quantity, tracer, sample) -> (tracer, N, {target: float}, {extra: float})."""
    analysis, quantity, tracer, sample = task
    _priors, target_names, ground_truth_fn, setup = get_pipeline(
        analysis, quantity, tracer_bin=tracer
    )
    extras = {}
    try:
        out = ground_truth_fn(setup, sample)
        vals = {n: float(out[n]) for n in target_names}
        extras = {k: float(out[k]) for k in _EXTRA_KEYS if k in out}
    except Exception as exc:  # noqa: BLE001
        print(f"  FAILED {tracer} N={sample['N_tracers']:.4g}: {exc}",
              file=sys.stderr)
        vals = {n: float("nan") for n in target_names}
    return tracer, float(sample["N_tracers"]), vals, extras


def n_grid(tracer: str, n_points: int, extend: float = 1.0,
           include_dr1: bool = False) -> np.ndarray:
    """``geomspace`` over the tracer's N box, widened by ``extend`` each way.

    ``include_dr1`` adds N_DR1 itself, which the DESI marker and the talk
    layout's normalisation need exactly rather than interpolated.
    """
    lo, hi = ntracers_range(tracer, "dr1")
    grid = np.geomspace(lo / extend, hi * extend, n_points)
    if include_dr1:
        grid = np.union1d(grid, [float(ntracers(tracer, "dr1"))])
    return grid


def sweep(
    analysis: str,
    quantity: str,
    tracers: list[str],
    n_points: int,
    workers: int,
    extend: float = 1.0,
    include_dr1: bool = False,
) -> tuple[dict, list[str]]:
    """``{tracer: (N_abs, y[n_points, n_targets], names, extras)}`` at the fiducial.

    ``extras`` maps each ``_EXTRA_KEYS`` entry the generator returned to an
    array over the same N rows (NaN where a point failed).
    """
    fid = fiducial_sample(analysis)
    # Probe target schema once (iso vs aniso bao bins differ).
    _p, target_names, _fn, _s = get_pipeline(
        analysis, quantity, tracer_bin=tracers[0]
    )
    tasks = []
    for tracer in tracers:
        for N in n_grid(tracer, n_points, extend, include_dr1):
            sample = dict(fid)
            sample["N_tracers"] = float(N)
            tasks.append((analysis, quantity, tracer, sample))

    print(
        f"Fiducial N_tracers sweep: {analysis}/{quantity}, "
        f"{len(tasks)} forecasts"
        + (f" on {workers} workers" if workers > 1 else " (serial)")
    )
    if workers <= 1:
        results = [_eval_point(t) for t in tasks]
    else:
        ctx = mp.get_context("spawn")
        # Covar/likelihood builds leak; recycle often (same reason as
        # generate_covar_data --maxtasksperchild).
        with ctx.Pool(workers, maxtasksperchild=8) as pool:
            results = pool.map(_eval_point, tasks, chunksize=1)

    # Target names can differ per tracer (bao iso vs aniso); store per-tracer.
    out: dict[str, tuple] = {}
    for tracer in tracers:
        rows = [r for r in results if r[0] == tracer]
        rows.sort(key=lambda r: r[1])
        names = list(rows[0][2].keys()) if rows else list(target_names)
        N = np.array([r[1] for r in rows], dtype=np.float64)
        y = np.array([[r[2][n] for n in names] for r in rows], dtype=np.float64)
        keys = sorted({k for r in rows for k in r[3]})
        extras = {k: np.array([r[3].get(k, np.nan) for r in rows], dtype=np.float64)
                  for k in keys}
        out[tracer] = (N, y, names, extras)
    return out, list(target_names)


def _pipeline_commit() -> str:
    """HEAD of the checkout the analysis code is imported from ("unknown" if none)."""
    import subprocess
    from tracer_forecast_emulator.bao import core as bao_core
    try:
        return subprocess.run(
            ["git", "-C", str(Path(bao_core.__file__).resolve().parent), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def default_cache_dir() -> Path:
    return Path(_scratch_root()) / "check_nz_scaling_cache"


def cached_sweep(analysis, quantity, tracers, n_points, workers, extend=1.0,
                 include_dr1=False, cache_dir: Path | None = None,
                 refresh: bool = False):
    """`sweep`, read from / written to a pickle so re-plotting needs no forecasts.

    The key is everything that sets the N rows (analysis, quantity, tracers,
    n_points, extend, include_dr1). The pipeline commit is stored beside the
    data and a mismatch is reported, not silently reused: the cache does not
    know about code changes, so pass ``--refresh`` after the pipeline changes.
    """
    import pickle

    if cache_dir is None:
        return sweep(analysis, quantity, tracers, n_points, workers,
                     extend=extend, include_dr1=include_dr1)
    key = (f"{analysis}_{quantity}_{'-'.join(tracers)}_n{n_points}"
           f"_ext{extend:g}{'_dr1' if include_dr1 else ''}.pkl")
    path = Path(cache_dir) / key
    commit = _pipeline_commit()
    if path.exists() and not refresh:
        with open(path, "rb") as f:
            blob = pickle.load(f)
        if blob.get("commit") != commit:
            print(f"  cache {path.name} was made at {blob.get('commit', '?')[:10]}, "
                  f"pipeline now at {commit[:10]}; pass --refresh if the labels "
                  "could have changed", file=sys.stderr)
        print(f"Loaded cached sweep {path}")
        return blob["data"], blob["target_names"]
    data, names = sweep(analysis, quantity, tracers, n_points, workers,
                        extend=extend, include_dr1=include_dr1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"data": data, "target_names": names, "commit": commit}, f)
    print(f"Saved sweep cache {path}")
    return data, names


# ---------------------------------------------------------------------------
# Emulator overlay
# ---------------------------------------------------------------------------
def emulator_dir(analysis: str, quantity: str, spec: str) -> Path:
    """A checkpoint directory from a version name or a path.

    An existing directory is used as given; anything else is a version under
    the deploy tree, ``emulator/{analysis}/models/dr1/base/{quantity}/{spec}``
    (`util.deploy_checkpoint_path`'s layout). Which version bedcosmo deploys is
    bedcosmo's ``emulators.yaml``, not this script's to know.
    """
    p = Path(spec).expanduser()
    if p.is_dir():
        return p
    p = (Path(_scratch_root()) / "bedcosmo" / "num_tracers" / "emulator"
         / analysis / "models" / "dr1" / "base" / quantity / spec)
    if not p.is_dir():
        raise SystemExit(f"--emulator {spec!r}: no such directory {p}")
    return p


def emulator_predict(ckpt_path: Path, analysis: str, quantity: str,
                     N: np.ndarray) -> tuple[list[str], np.ndarray, tuple[float, float] | None]:
    """Physical emulator targets at the fiducial cosmology, one row per N.

    Also returns the checkpoint's trained N_tracers range (``x_train_min`` /
    ``x_train_max``), or None on checkpoints that predate those keys.

    The same decode eval.py and bedcosmo use: `standardize_emulator_inputs`
    (which applies any ``log_inputs``), forward, then
    `decode_and_unscale`, which divides any ``scale_expressions`` (e.g.
    ``sigma_*:hrdrag``) back out. A checkpoint trained on a different quantity
    is refused -- scoring config labels against a Fourier sweep reports the
    frame gap as emulator error (AGENTS.md).
    """
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ck_q = ckpt.get("quantity")
    if ck_q is not None and ck_q != quantity:
        raise SystemExit(
            f"{ckpt_path}: trained on quantity {ck_q!r}, sweep is {quantity!r}")
    if ckpt.get("analysis", analysis) != analysis:
        raise SystemExit(f"{ckpt_path}: analysis {ckpt.get('analysis')!r} != {analysis!r}")
    model = load_model(ckpt)
    param_names = list(ckpt["param_names"])
    target_names = list(ckpt["target_names"])
    fid = fiducial_sample(analysis)
    rows = []
    for n in N:
        sample = {**fid, "N_tracers": float(n)}
        missing = [p for p in param_names if p not in sample]
        if missing:
            raise SystemExit(f"{ckpt_path}: no fiducial value for {missing}")
        rows.append([sample[p] for p in param_names])
    x_raw = np.asarray(rows, dtype=np.float32)
    x_norm = standardize_emulator_inputs(x_raw, ckpt)
    with torch.no_grad():
        y_norm = model(torch.from_numpy(x_norm)).cpu().numpy()
    y_lin = ckpt.get("y_linthresh")
    y = decode_and_unscale(
        y_norm, ckpt["y_mu"].cpu().numpy(), ckpt["y_sigma"].cpu().numpy(),
        target_names,
        log_normalize=ckpt.get("log_normalize", False),
        y_linthresh=y_lin.cpu().numpy() if y_lin is not None else None,
        scale_expressions=ckpt.get("scale_expressions") or [],
        x_raw=x_raw, param_names=param_names,
    )
    box = None
    if "x_train_min" in ckpt and "N_tracers" in param_names:
        j = param_names.index("N_tracers")
        box = (float(ckpt["x_train_min"][j]), float(ckpt["x_train_max"][j]))
    return target_names, np.asarray(y, dtype=np.float64), box


def emulator_overlay(sweep_data: dict, analysis: str, quantity: str,
                     spec: str) -> dict:
    """``{tracer: (N, y, names)}`` from ``{spec}/{tracer}.pt``, inside the box only.

    Evaluated on the live sweep's own N rows (so σ(D_V) can reuse that row's
    fiducial D/r_d), and masked to the training box: past it the net is
    extrapolating, which is not what this overlay claims to show. The box is
    the checkpoint's recorded N range where it has one (wide-N sets train far
    past `ntracers_range`), else `ntracers_range`.
    """
    d = emulator_dir(analysis, quantity, spec)
    out = {}
    for tracer, (N, _y, _names, _extras) in sweep_data.items():
        path = d / f"{tracer}.pt"
        if not path.exists():
            print(f"  emulator: no {path.name} in {d}, {tracer} skipped",
                  file=sys.stderr)
            continue
        names, y, box = emulator_predict(path, analysis, quantity, N)
        lo, hi = box if box is not None else ntracers_range(tracer, "dr1")
        inbox = (N >= lo * (1 - 1e-9)) & (N <= hi * (1 + 1e-9))
        y[~inbox] = np.nan
        out[tracer] = (N, y, names)
    print(f"Emulator overlay: {analysis}/{quantity} from {d}")
    return out


# ---------------------------------------------------------------------------
# DESI DR1 reference
# ---------------------------------------------------------------------------
def desi_reference(sweep_data: dict, analysis: str) -> dict:
    """``{tracer: {target: σ}}``: DESI DR1 stat-only, converted on OUR fiducial.

    The conversions (bao: σ_q × our D/r_d; shapefit: fractional σ(f σ_s8) × our
    f_sigmar_fid) read the forecast's own bookkeeping at N_DR1, which is why the
    sweep includes that point whenever this is asked for.
    """
    out = {}
    for tracer, (N, _y, _names, extras) in sweep_data.items():
        i = _dr1_row(tracer, N)
        fid = {k: float(v[i]) for k, v in extras.items()}
        try:
            out[tracer] = desi_dr1_stat_sigmas(analysis, tracer, fid)
        except (KeyError, FileNotFoundError, OSError) as exc:
            print(f"  DESI reference unavailable for {tracer}: {exc}",
                  file=sys.stderr)
    return out


def _dr1_row(tracer: str, N: np.ndarray) -> int:
    i = int(np.argmin(np.abs(np.log(N / float(ntracers(tracer, "dr1"))))))
    if not np.isclose(N[i], float(ntracers(tracer, "dr1")), rtol=1e-9):
        raise RuntimeError(f"{tracer}: sweep has no N_DR1 row (include_dr1 not set)")
    return i


# ---------------------------------------------------------------------------
# Representative σ (talk layout)
# ---------------------------------------------------------------------------
BAO_SIGMA_CHOICES = ("DV", "DH", "DM")
SHAPEFIT_SIGMA_CHOICES = ("qiso", "qap", "f_sigmar", "m")


def representative_sigma(analysis: str, choice: str, names: list[str],
                         y: np.ndarray, extras: dict) -> tuple[np.ndarray, str]:
    """(σ per row, target it came from) for one tracer's sweep rows.

    bao ``DV`` on an anisotropic bin is the AP combination of the emulator's
    (σ_DH, σ_DM, ρ) at each row's own fiducial D/r_d (`util.sigma_dv_over_rd`);
    isotropic bins (BGS, QSO) carry σ(D_V) directly, and are the only thing
    they carry, so a DH/DM choice falls back to D_V there and says so.
    """
    y = np.atleast_2d(y)
    col = {n: y[:, i] for i, n in enumerate(names)}
    if analysis == "shapefit":
        key = f"sigma_{choice}"
        return col[key], key
    if "sigma_DV_over_rd" in col:              # isotropic bin
        return col["sigma_DV_over_rd"], "sigma_DV_over_rd"
    if choice == "DV":
        return sigma_dv_over_rd(
            col["sigma_DH_over_rd"], col["sigma_DM_over_rd"], col["rho_DH_DM"],
            extras["DH_over_rd_fid"], extras["DM_over_rd_fid"],
            extras["DV_over_rd_fid"],
        ), "sigma_DV_over_rd"
    key = f"sigma_{choice}_over_rd"
    return col[key], key


def _curve_with_guides(ax, x, y, color, label, show_guides: bool):
    """Solid σ(N) plus faint 1/√N (dotted) and 1/N (long-dash) guides."""
    ax.plot(x, y, color=color, lw=1.8, label=label)
    if show_guides and len(x) >= 2 and y[0] > 0:
        ax.plot(x, y[0] * np.sqrt(x[0] / x), color=color, lw=1.0, ls=":", alpha=0.5)
        ax.plot(x, y[0] * (x[0] / x), color=color, lw=1.0, ls=(0, (6, 2)), alpha=0.5)


def plot_sweep(
    sweep_data: dict,
    analysis: str,
    space: str,
    quantity: str,
    out_path: Path,
    show_guides: bool = True,
    tracer_order: list[str] | None = None,
    matched_ylim: bool = False,
    desi: dict | None = None,
    emulator: dict | None = None,
    emulator_label: str = "emulator",
    shade_box: bool = False,
) -> Path:
    """One panel per tracer (2×3 for six bins); σ curves coloured by component.

    ``desi`` / ``emulator`` / ``shade_box`` are the opt-in overlays; with all
    three off the figure is the original one.
    """
    tracers = list(tracer_order) if tracer_order is not None else list(sweep_data)
    tracers = [t for t in tracers if t in sweep_data]
    if not tracers:
        raise RuntimeError("sweep produced no tracers")

    # Prefer 2×3 when we have six tracers (the usual bao/shapefit set); otherwise
    # pick a wide layout that stays close to that aspect.
    n = len(tracers)
    if n <= 3:
        nrows, ncols = 1, n
    elif n <= 6:
        nrows, ncols = 2, 3
    else:
        ncols = 3
        nrows = int(math.ceil(n / ncols))

    # Extra bottom strip for the shared legend — top legends fight ax titles
    # even with generous subplots_adjust / constrained_layout "outside".
    fig_h = 3.4 * nrows + 1.15
    overlays = bool(desi or emulator or shade_box)
    if overlays:
        # At most nine legend entries (four σ, two guides, three overlays) at
        # four per row: give them their own strip, in inches. The plain figure
        # keeps its original geometry exactly.
        leg_rows = 3
        fig_h += 0.3 * leg_rows + (0.4 if nrows == 1 else 0.0)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(4.2 * ncols, fig_h), squeeze=False,
    )
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)

    seen_sigma: list[str] = []
    for ax, tracer in zip(flat, tracers):
        N_abs, y, names = sweep_data[tracer][:3]
        N_fid = float(ntracers(tracer, "dr1"))
        x = N_abs / N_fid
        if shade_box:
            lo, hi = ntracers_range(tracer, "dr1")
            ax.axvspan(lo / N_fid, hi / N_fid, color="0.92", zorder=0, lw=0)
        if emulator and tracer in emulator:
            eN, ey, enames = emulator[tracer]
            for name in enames:
                if not name.startswith("sigma_"):
                    continue
                yy = ey[:, enames.index(name)]
                ok = np.isfinite(yy)
                if ok.any():
                    ax.plot(eN[ok] / N_fid, yy[ok], color=_SIGMA_COLOR.get(name, "0.35"),
                            **_EMU_STYLE, zorder=3)
        if desi and tracer in desi:
            for name in names:
                if name.startswith("sigma_") and name in desi[tracer]:
                    ax.plot(1.0, desi[tracer][name], ls="none", marker=MARKER_DESI,
                            ms=MS_DESI, mew=LW_DESI, zorder=Z_DESI,
                            color=_SIGMA_COLOR.get(name, "0.35"))
        for name in names:
            if not name.startswith("sigma_"):
                continue  # ρ is nearly flat in N; the reference figure is σ-only
            col = names.index(name)
            yy = y[:, col]
            ok = np.isfinite(yy) & np.isfinite(x) & (x > 0)
            if not ok.any():
                continue
            color = _SIGMA_COLOR.get(name, "0.35")
            label = _SIGMA_LABEL.get(name, name)
            _curve_with_guides(ax, x[ok], yy[ok], color, label, show_guides)
            if name not in seen_sigma:
                seen_sigma.append(name)
        ax.set_title(_label(tracer), fontsize=12)
        ax.set_xlabel(r"$N_{\rm tracers} / N_{\rm DR1}$")
        ax.grid(alpha=0.25, ls="--", lw=0.6)
        if matched_ylim and tracer in _MATCHED_YLIM:
            ax.set_ylim(*_MATCHED_YLIM[tracer])

    handles = [
        Line2D([0], [0], color=_SIGMA_COLOR.get(n, "0.35"), lw=1.8,
               label=_SIGMA_LABEL.get(n, n))
        for n in seen_sigma
    ]
    if show_guides:
        handles.extend([
            Line2D([0], [0], color="0.4", lw=1.0, ls=":",
                   label=r"$\propto 1/\sqrt{N_{\rm tracers}}$"),
            Line2D([0], [0], color="0.4", lw=1.0, ls=(0, (6, 2)),
                   label=r"$\propto 1/N_{\rm tracers}$"),
        ])
    if emulator:
        handles.append(Line2D([0], [0], color="0.4", **_EMU_STYLE,
                              label=emulator_label))
    if desi:
        handles.append(Line2D([0], [0], color="0.4", ls="none", marker=MARKER_DESI,
                              ms=MS_DESI, mew=LW_DESI, label="DESI DR1 (stat-only)"))
    if shade_box:
        handles.append(Patch(color="0.92", label="training $N$ box"))
    fig.subplots_adjust(
        left=0.06, right=0.99,
        bottom=0.14 if not overlays else (0.95 + 0.3 * leg_rows) / fig_h,
        top=0.90 if not overlays else 1.0 - 0.75 / fig_h,
        hspace=0.38, wspace=0.28,
    )
    fig.suptitle(
        f"{analysis} / {space} (quantity={quantity}): "
        f"per-tracer σ vs $N_{{\\rm tracers}}$ at fiducial cosmology",
        fontsize=13, y=0.97,
    )
    fig.legend(
        handles=handles, loc="lower center",
        ncol=min(len(handles), 5) if not overlays else min(len(handles), 4),
        bbox_to_anchor=(0.5, 0.02), fontsize=10, frameon=False,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # No bbox_inches='tight': it would collapse the reserved legend strip.
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


_TALK_SIGMA_TEX = {
    "sigma_DV_over_rd": r"D_V/r_d",
    "sigma_DH_over_rd": r"D_H/r_d",
    "sigma_DM_over_rd": r"D_M/r_d",
    "sigma_qiso": r"q_{\rm iso}",
    "sigma_qap": r"q_{\rm AP}",
    "sigma_f_sigmar": r"f\sigma_r",
    "sigma_m": r"m",
}
_TALK_TITLE = {
    ("bao", "config"): r"BAO, configuration space ($\xi$)",
    ("bao", "fourier_thetacoords"): r"BAO, Fourier space ($P(k)$, windowed)",
    ("bao", "fourier"): r"BAO, flat $\Lambda$CDM",
    ("bao", "covar"): r"BAO, Fourier space ($P(k)$, unwindowed)",
    ("shapefit", "covar"): r"ShapeFit, flat $\Lambda$CDM",
}


def talk_panel_data(analysis: str, choice: str, sweep_data: dict,
                    desi: dict | None, emulator: dict | None,
                    normalise: bool) -> dict:
    """Per tracer: x, live σ, emulator σ, DESI σ and the target it all came from.

    Normalised means divided by the LIVE forecast at N_DR1 -- the emulator and
    DESI included, so a reader sees their offset from the forecast rather than
    three curves forced through one point.
    """
    out = {}
    for tracer, (N, y, names, extras) in sweep_data.items():
        N_fid = float(ntracers(tracer, "dr1"))
        sig, key = representative_sigma(analysis, choice, names, y, extras)
        i = _dr1_row(tracer, N)
        norm = float(sig[i]) if normalise else 1.0
        row = {"x": N / N_fid, "sigma": sig / norm, "key": key, "norm": norm,
               "sigma_dr1": float(sig[i]), "emu": None, "desi": None}
        if emulator and tracer in emulator:
            eN, ey, enames = emulator[tracer]
            esig, _ = representative_sigma(analysis, choice, enames, ey, extras)
            row["emu"] = esig / norm
        if desi and tracer in desi and key in desi[tracer]:
            row["desi"] = float(desi[tracer][key]) / norm
        out[tracer] = row
    return out


def plot_talk(panels: list[dict], out_path: Path, normalise: bool = True,
              show_guides: bool = True, emulator_note: str = "",
              show_box: bool = True) -> list[Path]:
    """One panel per analysis; one curve per tracer in its `TRACER_COLORS` colour.

    Each ``panels`` entry: ``analysis``, ``quantity``, ``data``
    (`talk_panel_data`), ``tracers`` (draw order). Shape carries the estimator
    (solid forecast, dashed emulator, ``x`` DESI), colour the tracer
    (plotting/conventions.py). The DESI ``x`` takes the tracer's colour here,
    not black: every tracer's reference sits at x = 1, and a black stack of
    them could not be told apart.
    """
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(5.6 * n if n > 1 else 6.4, 4.9),
                             squeeze=False)
    yranges = []
    for ax, panel in zip(axes.ravel(), panels):
        data, tracers = panel["data"], panel["tracers"]
        xs, ys = [], []
        for tracer in tracers:
            if tracer not in data:
                continue
            row = data[tracer]
            color = TRACER_COLORS.get(tracer, "0.35")
            x, sig = row["x"], row["sigma"]
            ok = np.isfinite(sig) & (sig > 0)
            label = _label(tracer)
            if panel["analysis"] == "bao" and row["key"] != panel["requested_key"]:
                label += r" ($D_V$, iso)"
            ax.plot(x[ok], sig[ok], color=color, lw=2.2, label=label, zorder=4)
            xs.append(x[ok]); ys.append(sig[ok])
            if row["emu"] is not None:
                e = row["emu"]
                eok = np.isfinite(e) & (e > 0)
                ax.plot(x[eok], e[eok], color=color, **_EMU_STYLE, zorder=5)
                ys.append(e[eok])
            if row["desi"] is not None and np.isfinite(row["desi"]):
                ax.plot(1.0, row["desi"], ls="none", marker=MARKER_DESI, ms=MS_DESI + 1.5,
                        mew=LW_DESI + 0.4, color=color, zorder=Z_DESI)
                ys.append(np.array([row["desi"]]))
            if show_guides and not normalise:
                # Per tracer, through its own DR1 point: one shared line would
                # pass through none of them in absolute units.
                ax.plot(x[ok], row["sigma_dr1"] / np.sqrt(x[ok]), color=color,
                        lw=0.9, ls=":", alpha=0.6, zorder=2)

        ax.set_xscale("log")
        ax.set_yscale("log")
        if xs:
            xlo = min(float(v.min()) for v in xs)
            xhi = max(float(v.max()) for v in xs)
            if show_guides and normalise:
                gx = np.geomspace(xlo, xhi, 50)
                ax.plot(gx, 1.0 / np.sqrt(gx), color="0.25", lw=1.1, ls=":", zorder=3)
            ax.set_xlim(xlo / 1.08, xhi * 1.08)
            # Training N box per tracer: a rug of bars along the bottom edge.
            # Six overlapping vertical bands would read as one grey smear.
            trans = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
            drawn = [t for t in tracers if t in data] if show_box else []
            for k, tracer in enumerate(drawn):
                lo, hi = ntracers_range(tracer, "dr1")
                N_fid = float(ntracers(tracer, "dr1"))
                yk = 0.035 + 0.022 * (len(drawn) - 1 - k)
                ax.plot([lo / N_fid, hi / N_fid], [yk, yk], transform=trans,
                        color=TRACER_COLORS.get(tracer, "0.35"), lw=3.2,
                        alpha=0.55, solid_capstyle="butt", zorder=1)
            if ys:
                allv = np.concatenate([v[np.isfinite(v) & (v > 0)] for v in ys])
                yranges.append((float(allv.min()), float(allv.max())))
        ax.axvline(1.0, color="0.6", lw=0.8, ls="-", zorder=0)
        ax.grid(alpha=0.25, ls="--", lw=0.6, which="both")
        ax.set_xlabel(r"$N / N_{\rm DR1}$", fontsize=13)
        tex = _TALK_SIGMA_TEX.get(panel["requested_key"], panel["requested_key"])
        if normalise:
            ax.set_ylabel(rf"$\sigma({tex})\;/\;\sigma(N_{{\rm DR1}})$",
                          fontsize=13)
        else:
            ax.set_ylabel(rf"$\sigma({tex})$", fontsize=13)
        # The sweep holds θ at the fiducial; say so, as the Ω_m companion
        # figure says which N it holds.
        ax.set_title(_TALK_TITLE.get((panel["analysis"], panel["quantity"]),
                                     f"{panel['analysis']} / {panel['quantity']}")
                     + r", fiducial $\theta$", fontsize=13)
        ax.tick_params(labelsize=11)
        # Lower left, above the box rug: the curves fall from upper left to
        # lower right and the DESI markers sit at x = 1, so this corner is free.
        ax.legend(loc="lower left",
                  bbox_to_anchor=(0.0, 0.035 + 0.022 * len(tracers) if show_box else 0.0),
                  fontsize=10, frameon=False, ncol=2, handlelength=1.6,
                  columnspacing=1.0)
        _plain_log_ticks(ax.xaxis, (0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5))

    # Shared y range in normalised mode, so the two analyses read on one scale;
    # headroom below for the box rug.
    if yranges:
        groups = [list(range(len(yranges)))] if normalise else [[k] for k in range(len(yranges))]
        for g in groups:
            lo_y = min(yranges[k][0] for k in g)
            hi_y = max(yranges[k][1] for k in g)
            span = hi_y / lo_y
            for k in g:
                ax = axes.ravel()[k]
                ax.set_ylim(lo_y / span ** (0.25 if show_box else 0.06), hi_y * span ** 0.06)
                if normalise:
                    # Even steps in log (x1.25), so equal ratios read as
                    # equal gaps; plain-number steps look uneven on log y.
                    ticks = ((0.5, 0.64, 0.8, 1, 1.25, 1.6, 2, 2.5, 3.2)
                             if span < 4 else (0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5))
                    _plain_log_ticks(ax.yaxis, ticks)
                    ax.yaxis.set_minor_locator(mticker.NullLocator())
                    if not show_box:
                        # End the axis on labelled ticks (no box rug needs
                        # room below), so the range reads at a glance.
                        below = [t for t in ticks if t <= lo_y * 0.98]
                        above = [t for t in ticks if t >= hi_y * 1.02]
                        if below and above:
                            ax.set_ylim(below[-1], above[0])

    # "forecast" only earns a legend entry when something else is drawn beside it.
    has_emu = any(r["emu"] is not None for p_ in panels for r in p_["data"].values())
    has_desi = any(r["desi"] is not None for p_ in panels for r in p_["data"].values())
    handles = ([Line2D([0], [0], color="0.2", lw=2.2, label="forecast")]
               if (has_emu or has_desi) else [])
    if has_emu:
        handles.append(Line2D([0], [0], color="0.2", **_EMU_STYLE, label="emulator"))
    if has_desi:
        handles.append(Line2D([0], [0], color="0.2", ls="none", marker=MARKER_DESI,
                              ms=MS_DESI + 1.5, mew=LW_DESI + 0.4,
                              label="DESI DR1 (stat-only)"))
    if show_guides:
        handles.append(Line2D([0], [0], color="0.25", lw=1.1, ls=":",
                              label=r"$\propto N^{-1/2}$"))
    if show_box:
        handles.append(Line2D([0], [0], color="0.5", lw=3.2, alpha=0.55,
                              solid_capstyle="butt", label=r"training $N$ box"))
    ncol = len(handles) if n > 1 else min(len(handles), 3)
    if emulator_note:
        fig.text(0.99, 0.005, emulator_note, ha="right", va="bottom",
                 fontsize=8, color="0.45")
    rows = math.ceil(len(handles) / ncol)
    fig.legend(handles=handles, loc="lower center", ncol=ncol,
               bbox_to_anchor=(0.5, 0.0), fontsize=11, frameon=False)
    fig.subplots_adjust(left=0.11 if n == 1 else 0.07, right=0.98,
                        bottom=0.15 + 0.055 * rows, top=0.92,
                        wspace=0.18 if normalise else 0.28)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    for ext in (".png", ".pdf"):
        path = out_path.with_suffix(ext)
        fig.savefig(path, dpi=200)
        saved.append(path)
        print(f"Saved {path}")
    plt.close(fig)
    return saved


def _plain_log_ticks(axis, values):
    """Label a short log axis at ``values`` in plain numbers, not 10^x."""
    axis.set_major_locator(mticker.FixedLocator(values))
    axis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: f"{v:g}"))
    axis.set_minor_formatter(mticker.NullFormatter())


def _parse_per_analysis(values, analyses, flag) -> dict:
    """``X`` (every analysis) or ``analysis=X`` pairs -> ``{analysis: X or None}``."""
    out = {a: None for a in analyses}
    for v in values or []:
        if "=" in v:
            a, x = v.split("=", 1)
            if a not in analyses:
                raise SystemExit(f"{flag} {v!r}: {a!r} is not in --analysis {analyses}")
            out[a] = x
        else:
            for a in analyses:
                out[a] = v
    return out


def _usable_tracers(analysis: str, requested, only_own: bool) -> list[str]:
    """``requested`` (or every bin), minus those tracers.yaml cannot configure.

    ``only_own`` drops requested names the analysis does not fit, so one
    ``--tracers`` list can serve both analyses (LRG3_ELG1 is bao's, LRG3
    shapefit's).
    """
    from tracer_forecast_emulator.util import get_tracer_config

    tracers = list(requested) if requested else tracers_for(analysis)
    if requested and only_own:
        tracers = [t for t in tracers if t in tracers_for(analysis)]
    usable = []
    for t in tracers:
        try:
            get_tracer_config(t, analysis=analysis, data_release="dr1")
            usable.append(t)
        except ValueError as exc:
            print(f"skip {t}: {exc}", file=sys.stderr)
    return usable


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--analysis", required=True, nargs="+",
                   choices=["bao", "shapefit"],
                   help="One analysis (grid layout), or both (talk layout).")
    p.add_argument(
        "--space", required=True, nargs="+",
        help="Forecast space: bao={config,fourier,covar}; "
             "shapefit={fourier,covar} (both -> windowed covar). With two "
             "analyses, give one per analysis as analysis=space.",
    )
    p.add_argument(
        "--tracers", nargs="+", default=None,
        help="Subset of tracers (default: all bins for this analysis).",
    )
    p.add_argument("--n-points", type=int, default=9,
                   help="geomspace points per tracer across ntracers_range.")
    p.add_argument("--n-extend", type=float, default=1.0,
                   help="Widen the N sweep past the box by this factor each way "
                        "(1 = the box exactly).")
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel spawn workers (1 = serial).")
    p.add_argument("--no-guides", action="store_true",
                   help="Omit the per-curve 1/sqrt(N) guides on sigma panels.")
    p.add_argument(
        "--matched-ylim", action="store_true",
        help="Use fixed per-tracer y ranges (bao config↔fourier comparison).",
    )
    p.add_argument("--layout", choices=["grid", "talk"], default="grid",
                   help="grid: one panel per tracer, every σ (default). "
                        "talk: one panel per analysis, one σ per tracer.")
    p.add_argument("--desi", action="store_true",
                   help="Mark DESI DR1's stat-only σ at x = 1 (adds N_DR1 to "
                        "the sweep).")
    p.add_argument("--emulator", nargs="+", default=None, metavar="SPEC",
                   help="Overlay a checkpoint set: a version under "
                        "models/dr1/base/{quantity}/, or a directory of "
                        "{tracer}.pt; analysis=SPEC per analysis.")
    p.add_argument("--shade-box", action="store_true",
                   help="Shade each tracer's training N box (grid layout; the "
                        "talk layout always shows it).")
    p.add_argument("--bao-sigma", choices=BAO_SIGMA_CHOICES, default="DV",
                   help="Talk layout: the bao σ per tracer. DV is the AP "
                        "combination of the 2×2 on anisotropic bins.")
    p.add_argument("--shapefit-sigma", choices=SHAPEFIT_SIGMA_CHOICES,
                   default="f_sigmar", help="Talk layout: the shapefit σ per tracer.")
    p.add_argument("--no-box", action="store_true",
                   help="Talk layout: omit the training N box bars.")
    p.add_argument("--absolute", action="store_true",
                   help="Talk layout: absolute σ instead of σ / σ(N_DR1).")
    p.add_argument("--cache-dir", type=Path, default=default_cache_dir(),
                   help="Where sweep results are saved and re-read, so a figure "
                        "can be restyled without rerunning the forecasts "
                        "(default: $SCRATCH/check_nz_scaling_cache).")
    p.add_argument("--refresh", action="store_true",
                   help="Recompute the sweep and overwrite its cache entry "
                        "(after any change to the pipeline).")
    p.add_argument("--no-cache", action="store_true",
                   help="Neither read nor write the sweep cache.")
    p.add_argument(
        "--out", type=Path, default=None,
        help="Output PNG (default: plots_dir()/"
             "{analysis}_{space}_ntracers_scaling[_{subset}].png; talk: "
             "{analysis}_{space}[_...]_ntracers_talk[_{subset}].png + .pdf).",
    )
    args = p.parse_args(argv)

    analyses = list(dict.fromkeys(args.analysis))
    if args.layout == "grid" and len(analyses) != 1:
        raise SystemExit("the grid layout takes one --analysis; use --layout talk for both")
    spaces = _parse_per_analysis(args.space, analyses, "--space")
    if None in spaces.values():
        raise SystemExit(f"--space names no space for "
                         f"{[a for a, v in spaces.items() if v is None]}")
    emus = _parse_per_analysis(args.emulator, analyses, "--emulator")
    quantities = {a: resolve_quantity(a, spaces[a]) for a in analyses}
    talk = args.layout == "talk"
    include_dr1 = args.desi or talk

    results = {}
    for analysis in analyses:
        tracers = _usable_tracers(analysis, args.tracers, only_own=len(analyses) > 1)
        if not tracers:
            raise SystemExit(f"No usable tracers for {analysis}.")
        data, _ = cached_sweep(
            analysis, quantities[analysis], tracers, args.n_points, args.workers,
            extend=args.n_extend, include_dr1=include_dr1,
            cache_dir=None if args.no_cache else args.cache_dir,
            refresh=args.refresh)
        desi = desi_reference(data, analysis) if args.desi else None
        emu = (emulator_overlay(data, analysis, quantities[analysis], emus[analysis])
               if emus[analysis] else None)
        results[analysis] = (tracers, data, desi, emu)

    def _emu_label():
        used = [f"{a}: {Path(emus[a]).name}" for a in analyses if emus[a]]
        return "emulator (" + "; ".join(used) + ")" if used else "emulator"

    if not talk:
        analysis = analyses[0]
        tracers, data, desi, emu = results[analysis]
        all_tracers = tracers_for(analysis)
        tag = subset_tag(tracers, all_tracers)
        # Each overlay names itself in the filename, so the plain run's figure
        # is never overwritten by a decorated one.
        extra = ("_desi" if desi else "") \
            + (f"_emu-{Path(emus[analysis]).name}" if emu else "") \
            + ("_box" if args.shade_box else "") \
            + (f"_ext{args.n_extend:g}" if args.n_extend != 1.0 else "")
        out = args.out or (
            plots_dir()
            / f"{analysis}_{spaces[analysis]}_ntracers_scaling{extra}{tag}.png"
        )
        plot_sweep(
            data, analysis, spaces[analysis], quantities[analysis], out,
            show_guides=not args.no_guides,
            tracer_order=tracers,
            matched_ylim=args.matched_ylim,
            desi=desi, emulator=emu, emulator_label=_emu_label(),
            shade_box=args.shade_box,
        )
        _print_edges(data)
        if desi:
            _print_desi(analysis, data, desi)
        return

    normalise = not args.absolute
    panels = []
    for analysis in analyses:
        tracers, data, desi, emu = results[analysis]
        choice = args.bao_sigma if analysis == "bao" else args.shapefit_sigma
        requested = (f"sigma_{choice}_over_rd" if analysis == "bao"
                     else f"sigma_{choice}")
        pdata = talk_panel_data(analysis, choice, data, desi, emu, normalise)
        panels.append({"analysis": analysis, "quantity": quantities[analysis],
                       "data": pdata, "tracers": tracers,
                       "requested_key": requested})
        _print_talk(analysis, pdata)

    stem = "_".join(f"{a}_{spaces[a]}" for a in analyses)
    sig = "_".join(
        (args.bao_sigma if a == "bao" else args.shapefit_sigma) for a in analyses)
    # Tag only an explicit --tracers subset: bao's gated Lya_QSO would
    # otherwise mark every full talk figure as a subset.
    tag = subset_tag(sorted({t for a in analyses for t in results[a][0]}),
                     sorted({t for a in analyses for t in tracers_for(a)})) \
        if args.tracers else ""
    extra = ("_abs" if args.absolute else "") + ("_desi" if args.desi else "") \
        + ("_emu" if args.emulator else "") \
        + (f"_ext{args.n_extend:g}" if args.n_extend != 1.0 else "")
    out = args.out or (plots_dir() / f"{stem}_ntracers_talk_{sig}{extra}{tag}.png")
    plot_talk(panels, out, normalise=normalise, show_guides=not args.no_guides,
              show_box=not args.no_box,
              emulator_note=_emu_label() if args.emulator else "")


def _print_edges(data):
    # Compact numeric summary for sigma targets of the first name set.
    print("\n  sigma left→right edge (ratio vs 1/sqrt(N) expectation):")
    for tracer, (N, y, names, _extras) in data.items():
        sig_idx = [i for i, n in enumerate(names) if n.startswith("sigma_")]
        if not sig_idx or len(N) < 2:
            continue
        expect = float(np.sqrt(N[-1] / N[0]))
        bits = []
        for i in sig_idx:
            a, b = float(y[0, i]), float(y[-1, i])
            if not (np.isfinite(a) and np.isfinite(b) and b > 0):
                continue
            bits.append(f"{names[i]} {a:.4g}→{b:.4g} ({a/b:.2f}x)")
        if bits:
            print(f"    {_label(tracer):>10s}  " + "; ".join(bits)
                  + f"  [1/sqrt(N)={expect:.2f}x]")


def _print_desi(analysis, data, desi):
    print(f"\n  {analysis}: forecast σ at N_DR1 vs DESI DR1 stat-only (ratio ours/DESI):")
    for tracer, (N, y, names, _extras) in data.items():
        if tracer not in desi:
            continue
        i = _dr1_row(tracer, N)
        bits = [f"{n} {y[i, j]:.4g}/{desi[tracer][n]:.4g} ({y[i, j] / desi[tracer][n]:.3f})"
                for j, n in enumerate(names)
                if n.startswith("sigma_") and n in desi[tracer]]
        print(f"    {_label(tracer):>10s}  " + "; ".join(bits))


def _print_talk(analysis, pdata):
    print(f"\n  {analysis}: representative σ (forecast at N_DR1; others relative to it)")
    for tracer, r in pdata.items():
        i = int(np.argmin(np.abs(np.log(r["x"]))))
        bits = [f"{r['key']} = {r['sigma_dr1']:.4g}"]
        if r["desi"] is not None:
            bits.append(f"DESI/forecast {r['desi'] * r['norm'] / r['sigma_dr1']:.3f}")
        if r["emu"] is not None and np.isfinite(r["emu"][i]):
            bits.append(f"emulator/forecast {r['emu'][i] * r['norm'] / r['sigma_dr1']:.3f}")
        print(f"    {_label(tracer):>10s}  " + "; ".join(bits))


if __name__ == "__main__":
    main()
