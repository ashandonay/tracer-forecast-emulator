"""Overlay two emulator training sets on one targets triangle per tracer.

Sibling of ``visualize_training_data.py``: same IQR fencing and axis-scale
rules, but two series (``tab:blue`` / ``tab:orange``) instead of one. Useful
for comparing frames or versions that share a target schema — e.g. bao
``fourier_thetacoords/v2`` vs ``config/v5``.

If either directory carries a ``scale_info.json``, targets are unscaled to
physical units before plotting so a scaled rewrite is still comparable.

Usage:
    LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \\
      ~/miniconda3/envs/emulator/bin/python plotting/compare_data.py \\
      $SCRATCH/bedcosmo/num_tracers/emulator/bao/training_data/dr1/base/fourier_thetacoords/v2 \\
      $SCRATCH/bedcosmo/num_tracers/emulator/bao/training_data/dr1/base/config/v5
"""
from __future__ import annotations

import argparse
import glob
import os
import textwrap
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt
import numpy as np

from tracer_forecast_emulator.plotting.scales import log_bins, pick_scale, set_log_or_symlog  # noqa: E402
from tracer_forecast_emulator.plotting.visualize_training_data import _display_range  # noqa: E402
from tracer_forecast_emulator.util import load_scale_expressions, plots_dir, unscale_targets  # noqa: E402

# Default linear: IQR fencing already pulls the frame onto the bulk, so a
# multi-decade sigma no longer needs a log axis to stay readable. Pass
# scale="auto" (CLI --auto-scale) to restore pick_scale's log/symlog choice.

_COLOR_A = "tab:blue"
_COLOR_B = "tab:orange"
_OFF = "crimson"


def _short_label(data_dir: str) -> str:
    """Prefer ``{space}/{version}`` from a training_data path; else basename."""
    parts = os.path.normpath(os.path.abspath(data_dir)).split(os.sep)
    if "training_data" in parts:
        tail = parts[parts.index("training_data") + 1 :]
        if len(tail) >= 2:
            return "/".join(tail[-2:])
        if tail:
            return tail[-1]
    return os.path.basename(os.path.abspath(data_dir)) or data_dir


def _list_tracers(data_dir: Path, split: str) -> list[str]:
    files = sorted(glob.glob(str(data_dir / f"*_{split}.npz")))
    if not files:
        raise FileNotFoundError(f"No *_{split}.npz in {data_dir}")
    suffix = f"_{split}.npz"
    return [os.path.basename(f)[: -len(suffix)] for f in files]


def _load_targets(data_dir: Path, tracer: str, split: str):
    f = data_dir / f"{tracer}_{split}.npz"
    if not f.is_file():
        raise FileNotFoundError(f"Missing {f}")
    a = np.load(f, allow_pickle=True)
    x = a["x"].astype(np.float64)
    y = a["y"].astype(np.float64)
    pn, tn = list(a["param_names"]), list(a["target_names"])
    exprs = load_scale_expressions(str(data_dir))
    if exprs:
        print(f"    {data_dir.name}: unscale y /= {' * '.join(exprs)}")
        y = unscale_targets(y, exprs, x, pn, tn).astype(np.float64)
    return x, y, pn, tn


def triangle_compare(
    y_a: np.ndarray,
    y_b: np.ndarray,
    target_names,
    title: str,
    label_a: str,
    label_b: str,
    out_path: Path,
    *,
    scale: str = "linear",
    min_decades: float = 2.0,
    panel: float = 3.5,
    clip_iqr: float = 25.0,
):
    """Lower-triangle targets plot with two overlaid series.

    ``scale`` is ``"linear"`` (default) or ``"auto"`` (``pick_scale`` per axis).
    ``clip_iqr`` defaults to 25 (vs 3 in ``visualize_training_data``) so linear
    sigma axes keep nearly all of the right tail inside the frame.
    """
    if scale not in ("linear", "auto"):
        raise ValueError(f"scale must be 'linear' or 'auto', got {scale!r}")
    n = len(target_names)
    y_all = np.concatenate([y_a, y_b], axis=0)
    if scale == "linear":
        scales = ["linear"] * n
    else:
        scales = [pick_scale(y_all[:, i], min_decades=min_decades) for i in range(n)]
    rng = [_display_range(y_all[:, i], scales[i], k=clip_iqr) for i in range(n)]

    fig, axes = plt.subplots(n, n, figsize=(panel * n, panel * n), squeeze=False)
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                vals_a, vals_b = y_a[:, i], y_b[:, i]
                lo, hi = rng[i] if rng[i] is not None else (
                    float(np.nanmin(y_all[:, i])),
                    float(np.nanmax(y_all[:, i])),
                )
                inr = y_all[:, i]
                inr = inr[(inr >= lo) & (inr <= hi)]
                use_log = scales[i] != "linear"
                bins = (
                    log_bins(inr, min_decades=min_decades)
                    if use_log
                    else np.linspace(lo, hi, 41)
                )
                # Per-series counts: the two sets need not share a row count.
                n_lo = int((vals_a < lo).sum() + (vals_b < lo).sum())
                n_hi = int((vals_a > hi).sum() + (vals_b > hi).sum())
                # Fraction of rows per bin, not density: the sets may differ in
                # size, and density divides by bin width in data units, which
                # misreads on a log axis where geomspace widths span decades.
                # log_bins is equal-width in the axis's own scale, so a fraction
                # per bin compares bar for bar on linear, log and symlog alike.
                a_p = np.clip(vals_a, bins[0], bins[-1])
                b_p = np.clip(vals_b, bins[0], bins[-1])
                ax.hist(
                    a_p,
                    bins=bins,
                    histtype="stepfilled",
                    alpha=0.45,
                    color=_COLOR_A,
                    edgecolor=_COLOR_A,
                    linewidth=0.8,
                    weights=np.full(len(a_p), 1.0 / len(a_p)),
                    label=label_a,
                )
                ax.hist(
                    b_p,
                    bins=bins,
                    histtype="stepfilled",
                    alpha=0.45,
                    color=_COLOR_B,
                    edgecolor=_COLOR_B,
                    linewidth=0.8,
                    weights=np.full(len(b_p), 1.0 / len(b_p)),
                    label=label_b,
                )
                for cnt, span in ((n_lo, (bins[0], bins[1])), (n_hi, (bins[-2], bins[-1]))):
                    if cnt:
                        ax.axvspan(*span, color=_OFF, alpha=0.22, zorder=0)
                if n_lo or n_hi:
                    ax.set_title(
                        f"{n_lo} below / {n_hi} above range",
                        fontsize=9,
                        color=_OFF,
                        pad=3,
                    )
                if use_log:
                    set_log_or_symlog(ax, "x", inr, min_decades=min_decades)
                if rng[i] is not None:
                    ax.set_xlim(lo, hi)
                ax.set_ylabel("Fraction" if j == 0 else "")
                if i == 0 and j == 0:
                    ax.legend(fontsize=8, loc="upper right")
            else:
                for yv, color, label in (
                    (y_a, _COLOR_A, label_a),
                    (y_b, _COLOR_B, label_b),
                ):
                    xv, yrow, xr, yr = yv[:, j], yv[:, i], rng[j], rng[i]
                    ok = np.ones(len(yv), dtype=bool)
                    if xr is not None:
                        ok &= (xv >= xr[0]) & (xv <= xr[1])
                    if yr is not None:
                        ok &= (yrow >= yr[0]) & (yrow <= yr[1])
                    ax.scatter(
                        xv[ok],
                        yrow[ok],
                        s=5,
                        color=color,
                        alpha=0.35,
                        linewidths=0,
                        label=label,
                        rasterized=True,
                    )
                    if not ok.all():
                        ex = np.clip(xv[~ok], *xr) if xr is not None else xv[~ok]
                        ey = np.clip(yrow[~ok], *yr) if yr is not None else yrow[~ok]
                        ax.scatter(
                            ex,
                            ey,
                            s=34,
                            marker="x",
                            color=_OFF,
                            linewidths=1.3,
                            zorder=5,
                            clip_on=False,
                        )
                if scales[j] != "linear":
                    set_log_or_symlog(ax, "x", y_all[:, j], min_decades=min_decades)
                if scales[i] != "linear":
                    set_log_or_symlog(ax, "y", y_all[:, i], min_decades=min_decades)
                if rng[j] is not None:
                    ax.set_xlim(*rng[j])
                if rng[i] is not None:
                    ax.set_ylim(*rng[i])
            if i == n - 1:
                ax.set_xlabel(target_names[j], fontsize=11)
            if j == 0 and i != j:
                ax.set_ylabel(target_names[i], fontsize=11)
            ax.tick_params(labelsize=8)
            for lab in ax.get_xticklabels():
                lab.set_rotation(45)

    # Keep the title inside the axes width: wrap aggressively, reserve a top
    # strip with tight_layout(rect=...), and avoid y>1 / va='bottom' which
    # pushed a one-line title past the axes and made bbox_inches='tight'
    # invent a wide empty margin around a long centered string.
    fontsize = 12
    # ~9 chars/inch at this size is conservative enough that the title's
    # ink bbox stays inside the subplot grid, so tight-save does not grow.
    chars = max(36, int(fig.get_figwidth() * 9 * 12 / fontsize))
    full = f"{title}\ntargets  (n={len(y_a)} / {len(y_b)})"
    wrapped = "\n".join(
        line
        for para in full.split("\n")
        for line in (textwrap.wrap(para, width=chars) or [""])
    )
    n_title_lines = wrapped.count("\n") + 1
    top = min(0.92, 1.0 - 0.04 * n_title_lines)
    fig.suptitle(wrapped, fontsize=fontsize)
    fig.tight_layout(rect=[0, 0, 1, top])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out_path


def compare_datasets(
    dir_a: Path,
    dir_b: Path,
    *,
    split: str = "train",
    tracers: list[str] | None = None,
    out_dir: Path | None = None,
    label_a: str | None = None,
    label_b: str | None = None,
    scale: str = "linear",
    min_decades: float = 2.0,
    clip_iqr: float = 25.0,
) -> list[Path]:
    dir_a, dir_b = Path(dir_a), Path(dir_b)
    label_a = label_a or _short_label(str(dir_a))
    label_b = label_b or _short_label(str(dir_b))
    out_dir = Path(out_dir) if out_dir is not None else plots_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    tracers_a = set(_list_tracers(dir_a, split))
    tracers_b = set(_list_tracers(dir_b, split))
    common = sorted(tracers_a & tracers_b)
    if tracers is not None:
        wanted = list(tracers)
        missing = [t for t in wanted if t not in common]
        if missing:
            raise FileNotFoundError(
                f"tracers not in both dirs for split={split!r}: {missing} "
                f"(a={sorted(tracers_a)}, b={sorted(tracers_b)})"
            )
        common = wanted
    if not common:
        raise FileNotFoundError(
            f"No shared tracers between {dir_a} and {dir_b} (split={split})"
        )

    print(f"A: {dir_a}  ({label_a})")
    print(f"B: {dir_b}  ({label_b})")
    print(f"split={split}  tracers={common}  scale={scale}")
    print(f"out={out_dir}")

    written: list[Path] = []
    for tracer in common:
        print(f"\n--- {tracer} ---")
        _, y_a, _, tn_a = _load_targets(dir_a, tracer, split)
        _, y_b, _, tn_b = _load_targets(dir_b, tracer, split)
        if tn_a != tn_b:
            raise ValueError(
                f"{tracer}: target schema mismatch\n  A {tn_a}\n  B {tn_b}"
            )
        print(f"  targets {tn_a}  n_A={len(y_a)}  n_B={len(y_b)}")
        # Compact title — the long describe_dataset string overflowed the figure
        # width and bbox_inches='tight' padded a blank strip on either side.
        title = f"{tracer}: {label_a} vs {label_b}  ({split})"
        # Filename stem: keep path separators out of the name.
        stem_a = label_a.replace("/", "_")
        stem_b = label_b.replace("/", "_")
        out = out_dir / f"bao_compare_data_{tracer}_{stem_a}_vs_{stem_b}.png"
        triangle_compare(
            y_a,
            y_b,
            tn_a,
            title,
            label_a,
            label_b,
            out,
            scale=scale,
            min_decades=min_decades,
            clip_iqr=clip_iqr,
        )
        print(f"  saved {out}")
        written.append(out)
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("dir_a", type=Path, help="First training-data directory")
    ap.add_argument("dir_b", type=Path, help="Second training-data directory")
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument(
        "--tracers",
        nargs="+",
        default=None,
        help="Subset of tracers (default: intersection of both dirs)",
    )
    ap.add_argument(
        "--label-a",
        default=None,
        help="Legend / filename label for dir_a (default: space/version from path)",
    )
    ap.add_argument(
        "--label-b",
        default=None,
        help="Legend / filename label for dir_b (default: space/version from path)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory (default: util.plots_dir())",
    )
    ap.add_argument(
        "--iqr-clip",
        type=float,
        default=25.0,
        metavar="K",
        help="Clip axes to K*IQR past the quartiles; 0 disables (default 25; "
             "much looser than visualize_training_data's 3 so linear sigma "
             "axes keep nearly all of the right tail)",
    )
    ap.add_argument(
        "--auto-scale",
        action="store_true",
        help="Use pick_scale (log/symlog when the bulk spans --min-decades). "
             "Default is linear: IQR fencing already frames the bulk.",
    )
    ap.add_argument(
        "--min-decades",
        type=float,
        default=2.0,
        help="With --auto-scale, span in decades before log/symlog (default 2)",
    )
    args = ap.parse_args(argv)
    paths = compare_datasets(
        args.dir_a,
        args.dir_b,
        split=args.split,
        tracers=args.tracers,
        out_dir=args.out,
        label_a=args.label_a,
        label_b=args.label_b,
        scale="auto" if args.auto_scale else "linear",
        min_decades=args.min_decades,
        clip_iqr=args.iqr_clip,
    )
    print(f"\nWrote {len(paths)} figures.")


if __name__ == "__main__":
    main()
