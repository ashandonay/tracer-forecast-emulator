"""Compare two emulator families on shared held-out draws.

CLI sibling of ``visualize_training_data.py``: run it directly; it does not
import from ``bao/`` or ``shapefit/``. Both families are scored in physical
units via ``decode_and_unscale``, on the *unscaled* dataset's test split so the
ground truth is the same rows for both.

Figures mirror ``eval.py``'s relative- and absolute-error histograms, but with
two overlaid series (``tab:blue`` = unscaled, ``tab:orange`` = scaled) instead
of Om-band stacking.

Usage:
    python plotting/compare_emulators.py
    python plotting/compare_emulators.py --tracers LRG2 ELG2
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

# Repo root is the importable package (flat layout); support both
# `python plotting/compare_emulators.py` and package imports.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util import (  # noqa: E402
    _scratch_root,
    build_model,
    decode_and_unscale,
    emulator_per_target_error,
    get_default_save_path,
    plots_dir,
)

_COLOR_A = "tab:blue"
_COLOR_B = "tab:orange"
_LABEL_A = "unscaled"
_LABEL_B = "scaled"

_DEFAULT_TRACERS = ["BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO"]


def _default_models_root(analysis: str, quantity: str, cosmo_model: str, data_release: str) -> Path:
    return (
        Path(_scratch_root())
        / "bedcosmo"
        / "num_tracers"
        / "emulator"
        / analysis
        / "models"
        / data_release
        / cosmo_model
        / quantity
    )


def _default_dirs(analysis: str, quantity: str, cosmo_model: str, data_release: str):
    models = _default_models_root(analysis, quantity, cosmo_model, data_release)
    data_root = Path(
        get_default_save_path(
            analysis=analysis,
            quantity=quantity,
            cosmo_model=cosmo_model,
            data_release=data_release,
        )
    )
    return {
        "unscaled_dir": models / "v2",
        "scaled_dir": models / "v2_sigma_hrdrag_scaled",
        "data_dir": data_root / "v2",
    }


def _model_path(models_dir: Path, tracer: str) -> Path:
    p = models_dir / f"{tracer}.pt"
    if not p.is_file():
        raise FileNotFoundError(f"No checkpoint at {p}")
    return p


def _load_test_split(data_dir: Path, tracer: str):
    f = data_dir / f"{tracer}_test.npz"
    if not f.is_file():
        raise FileNotFoundError(f"No test split at {f}")
    a = np.load(f, allow_pickle=True)
    print(f"  held-out test split: {f}  (n={len(a['x'])})")
    return (
        a["x"].astype(np.float32),
        a["y"].astype(np.float32),
        list(a["target_names"]),
        list(a["param_names"]),
    )


def predict(model_path: Path, x_raw: np.ndarray, param_names, device):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    if list(ckpt["param_names"]) != list(param_names):
        raise ValueError(
            f"{model_path}: param_names {ckpt['param_names']} != split {param_names}"
        )
    model = build_model(
        analysis=ckpt.get("analysis", "bao"),
        architecture=ckpt.get("architecture", "resnet"),
        in_dim=len(ckpt["param_names"]),
        out_dim=len(ckpt["target_names"]),
        hidden_dim=ckpt["hidden_dim"],
        n_hidden=ckpt["n_hidden"],
        dropout=ckpt.get("dropout", 0.0),
        expand=ckpt.get("expand", 4),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    x_mu = ckpt["x_mu"].cpu().numpy()
    x_sigma = ckpt["x_sigma"].cpu().numpy()
    y_mu = ckpt["y_mu"].cpu().numpy()
    y_sigma = ckpt["y_sigma"].cpu().numpy()
    log_normalize = ckpt.get("log_normalize", False)
    y_linthresh = (
        ckpt["y_linthresh"].cpu().numpy() if ckpt.get("y_linthresh") is not None else None
    )
    scale_expressions = ckpt.get("scale_expressions") or []
    if scale_expressions:
        print(f"    {model_path.name}: invert y *= {' * '.join(scale_expressions)}")

    x_norm = (x_raw - x_mu) / x_sigma
    with torch.no_grad():
        y_pred_norm = model(torch.from_numpy(x_norm).to(device)).cpu().numpy()
    return decode_and_unscale(
        y_pred_norm,
        y_mu,
        y_sigma,
        ckpt["target_names"],
        log_normalize=log_normalize,
        y_linthresh=y_linthresh,
        scale_expressions=scale_expressions,
        x_raw=x_raw,
        param_names=param_names,
    ), list(ckpt["target_names"])


def _error_figure(
    kind: str,
    tracer: str,
    target_names,
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    out_path: Path,
    *,
    n_bins: int = 45,
):
    """kind: 'rel' (|dy|/|y|) or 'abs' (|dy|). Overlaid histos, shared bins."""
    abs_a = np.abs(pred_a - y_true)
    abs_b = np.abs(pred_b - y_true)
    n_targets = len(target_names)
    ncols = min(n_targets, 4)
    nrows = math.ceil(n_targets / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).flatten()

    for i, name in enumerate(target_names):
        ax = axes[i]
        if kind == "rel":
            vals_a = abs_a[:, i] / np.maximum(np.abs(y_true[:, i]), 1e-12)
            vals_b = abs_b[:, i] / np.maximum(np.abs(y_true[:, i]), 1e-12)
            xlab = "log10 relative error"
        else:
            vals_a = abs_a[:, i]
            vals_b = abs_b[:, i]
            xlab = "log10 absolute error  [target units]"

        pos = np.concatenate(
            [
                vals_a[np.isfinite(vals_a) & (vals_a > 0)],
                vals_b[np.isfinite(vals_b) & (vals_b > 0)],
            ]
        )
        if pos.size == 0:
            ax.set_visible(False)
            continue
        lo = np.percentile(pos, 0.5) * 1e-2
        lg_a = np.log10(np.clip(vals_a, lo, None))
        lg_b = np.log10(np.clip(vals_b, lo, None))
        combined = np.concatenate([lg_a[np.isfinite(lg_a)], lg_b[np.isfinite(lg_b)]])
        bins = np.linspace(np.percentile(combined, 0.5), np.percentile(combined, 99.5), n_bins)

        ax.hist(
            lg_a,
            bins=bins,
            histtype="stepfilled",
            alpha=0.45,
            color=_COLOR_A,
            edgecolor=_COLOR_A,
            linewidth=0.8,
            label=_LABEL_A,
        )
        ax.hist(
            lg_b,
            bins=bins,
            histtype="stepfilled",
            alpha=0.45,
            color=_COLOR_B,
            edgecolor=_COLOR_B,
            linewidth=0.8,
            label=_LABEL_B,
        )
        med_a = float(np.median(vals_a[np.isfinite(vals_a)]))
        med_b = float(np.median(vals_b[np.isfinite(vals_b)]))
        ax.axvline(np.log10(med_a), color=_COLOR_A, ls="--", lw=1.2)
        ax.axvline(np.log10(med_b), color=_COLOR_B, ls="--", lw=1.2)
        if kind == "rel":
            head = f"med {_LABEL_A} {med_a * 100:.2f}%  {_LABEL_B} {med_b * 100:.2f}%"
        else:
            head = f"med {_LABEL_A} {med_a:.3g}  {_LABEL_B} {med_b:.3g}"
        ax.set_xlabel(xlab, fontsize=8)
        ax.set_ylabel("Count")
        ax.set_title(f"{name}\n{head}", fontsize=9)
        ax.legend(fontsize=7, loc="upper right")

    for i in range(n_targets, len(axes)):
        axes[i].set_visible(False)

    word = "RELATIVE" if kind == "rel" else "ABSOLUTE"
    fig.suptitle(
        f"{tracer} — {word} error  ({_LABEL_A} vs {_LABEL_B}, n={len(y_true)})\n"
        f"dashed = per-series median",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_path}")


def _score_tracer(
    tracer: str,
    *,
    unscaled_dir: Path,
    scaled_dir: Path,
    data_dir: Path,
    device,
    out_dir: Path,
):
    print(f"\n--- {tracer} ---")
    x_raw, y_stored, target_names, param_names = _load_test_split(data_dir, tracer)
    # Unscaled split is already physical; leave y as-is. (A scaled split would
    # need unscale_targets — we deliberately read the unscaled dataset.)
    y_true = y_stored

    path_a = _model_path(unscaled_dir, tracer)
    path_b = _model_path(scaled_dir, tracer)
    print(f"  {_LABEL_A}: {path_a}")
    pred_a, targets_a = predict(path_a, x_raw, param_names, device)
    print(f"  {_LABEL_B}: {path_b}")
    pred_b, targets_b = predict(path_b, x_raw, param_names, device)
    if targets_a != target_names or targets_b != target_names:
        raise ValueError(
            f"{tracer}: target mismatch split={target_names} "
            f"a={targets_a} b={targets_b}"
        )

    err_a = emulator_per_target_error(pred_a, y_true, target_names)
    err_b = emulator_per_target_error(pred_b, y_true, target_names)
    for j, name in enumerate(target_names):
        print(
            f"  median phys err {name}: "
            f"{_LABEL_A} {np.median(err_a[:, j]):.4g}  "
            f"{_LABEL_B} {np.median(err_b[:, j]):.4g}"
        )

    _error_figure(
        "rel",
        tracer,
        target_names,
        y_true,
        pred_a,
        pred_b,
        out_dir / f"bao_compare_emulators_{tracer}_rel.png",
    )
    _error_figure(
        "abs",
        tracer,
        target_names,
        y_true,
        pred_a,
        pred_b,
        out_dir / f"bao_compare_emulators_{tracer}_abs.png",
    )


def main(argv=None):
    defaults = _default_dirs("bao", "fourier", "base", "dr1")
    parser = argparse.ArgumentParser(
        description="Overlay unscaled vs scaled emulator error histograms (eval-style)."
    )
    parser.add_argument(
        "--unscaled-dir",
        type=Path,
        default=defaults["unscaled_dir"],
        help=f"Directory of unscaled {{tracer}}.pt files (default: {defaults['unscaled_dir']})",
    )
    parser.add_argument(
        "--scaled-dir",
        type=Path,
        default=defaults["scaled_dir"],
        help=f"Directory of scaled {{tracer}}.pt files (default: {defaults['scaled_dir']})",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=defaults["data_dir"],
        help=(
            "Unscaled training-data directory whose {{tracer}}_test.npz provides "
            f"shared ground truth (default: {defaults['data_dir']})"
        ),
    )
    parser.add_argument(
        "--tracers",
        nargs="+",
        default=_DEFAULT_TRACERS,
        help=f"Tracers to compare (default: {' '.join(_DEFAULT_TRACERS)})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Where to write PNGs (default: util.plots_dir()).",
    )
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir or plots_dir()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")
    print(f"Unscaled models: {args.unscaled_dir}")
    print(f"Scaled models:   {args.scaled_dir}")
    print(f"Test-split data: {args.data_dir}")
    print(f"Output:          {out_dir}")

    for tracer in args.tracers:
        _score_tracer(
            tracer,
            unscaled_dir=args.unscaled_dir,
            scaled_dir=args.scaled_dir,
            data_dir=args.data_dir,
            device=device,
            out_dir=out_dir,
        )


if __name__ == "__main__":
    main()
