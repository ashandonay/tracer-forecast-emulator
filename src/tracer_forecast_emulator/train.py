import argparse
import os
import sys
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import mlflow
import yaml
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tracer_forecast_emulator.util import (
    git_provenance as _git_provenance,
    get_default_save_path,
    _next_version,
    TRACER_TYPE_CHOICES,
    build_model,
    model_label,
    decode_emulator_outputs,
    decode_and_unscale,
    load_scale_expressions,
    load_sigma_cap,
    unscale_targets,
    transform_emulator_targets_forward,
    transform_emulator_inputs,
    covariance_layout,
    emulator_covariance_error,
    mlflow_tracking_uri as util_mlflow_tracking_uri,
    mlflow_tracking_dir as util_mlflow_tracking_dir,
    NETWORK_CHECKPOINT_IDENTITY,
    quantity_coords,
)
from tracer_forecast_emulator.eval import run_eval

def load_data(data_path: str, tracer_bin: str | None = None) -> Dict[str, np.ndarray]:
    """Load the train and test splits from ``data_path``.

    Reads ``{tracer_bin}_{train,test}.npz`` when that file exists, else
    ``{train,test}.npz``. Each file holds ``x``, ``y``, ``param_names`` and
    ``target_names``, and optionally ``target_mask``: a boolean array shaped
    like ``y`` that marks the targets each row carries, for a dataset whose
    rows do not all carry the same targets (one network over tracers with
    different targets). It loads as ``mask_train`` / ``mask_test``, or None when
    absent, in which case every target applies to every row; it must be in
    both splits or in neither. Rows with a non-finite input or carried label
    are dropped, and masked-out labels are filled (see ``_fill_masked_targets``).
    """
    if tracer_bin and os.path.isfile(f"{data_path}/{tracer_bin}_train.npz"):
        train_file = f"{data_path}/{tracer_bin}_train.npz"
        test_file = f"{data_path}/{tracer_bin}_test.npz"
    else:
        train_file = f"{data_path}/train.npz"
        test_file = f"{data_path}/test.npz"
    print(f"Loading data: {train_file}")
    train = np.load(train_file, allow_pickle=True)
    test = np.load(test_file, allow_pickle=True)
    data = {
        "x_train": train["x"].astype(np.float32),
        "y_train": train["y"].astype(np.float32),
        "x_test": test["x"].astype(np.float32),
        "y_test": test["y"].astype(np.float32),
        "param_names": train["param_names"],
        "target_names": train["target_names"],
        "mask_train": (train["target_mask"].astype(bool) if "target_mask" in train.files else None),
        "mask_test": (test["target_mask"].astype(bool) if "target_mask" in test.files else None),
    }
    if (data["mask_train"] is None) != (data["mask_test"] is None):
        raise ValueError("target_mask must be in both the train and the test split, or in neither")
    _drop_nonfinite_rows(data)
    if data["mask_train"] is not None:
        _fill_masked_targets(data)
    return data


def _fill_masked_targets(data: Dict[str, np.ndarray]) -> None:
    """Give masked-out label entries a finite stand-in, in place.

    The stand-in is the column's median over the train rows that carry it, so
    every transform downstream (symlog, scaling) stays finite. Masked entries
    never reach the loss, the standardization statistics or any metric.
    """
    y, m = data["y_train"], data["mask_train"]
    names = data["target_names"].tolist()
    empty = [names[j] for j in range(y.shape[1]) if not m[:, j].any()]
    if empty:
        raise ValueError(f"no training row carries target(s) {empty}")
    fill = np.array([np.median(y[m[:, j], j]) for j in range(y.shape[1])], dtype=y.dtype)
    for split in ("train", "test"):
        ys, ms = data[f"y_{split}"], data[f"mask_{split}"]
        data[f"y_{split}"] = np.where(ms, ys, fill[None, :]).astype(ys.dtype)


def create_scheduler(optimizer, run_args):
    # Setup
    steps_per_cycle = run_args["total_steps"] // run_args["n_cycles"]
    initial_lr = run_args["initial_lr"]
    final_lr = run_args["final_lr"]

    # Get warmup fraction, defaulting to 0.0 (no warmup)
    warmup_fraction = run_args.get("warmup_fraction", 0.0)
    warmup_steps = int(warmup_fraction * run_args["total_steps"])

    if run_args["scheduler_type"] == "constant":
        if warmup_steps > 0:
            # Create a warmup + constant schedule
            def lr_lambda(step):
                if step < warmup_steps:
                    # Linear warmup from 0 to initial_lr
                    return step / warmup_steps
                else:
                    # Constant at initial_lr
                    return 1.0
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            scheduler = torch.optim.lr_scheduler.ConstantLR(
                optimizer, 
                factor=1.0
                )
    elif run_args["scheduler_type"] == "cosine":
        if warmup_steps > 0:
            # Create a warmup + cosine schedule
            def lr_lambda(step):
                if step < warmup_steps:
                    # Linear warmup from 0 to initial_lr
                    return step / warmup_steps
                else:
                    # Cosine decay from initial_lr to final_lr
                    adjusted_step = step - warmup_steps
                    adjusted_total_steps = run_args["total_steps"] - warmup_steps
                    cosine_factor = 0.5 * (1 + np.cos(np.pi * adjusted_step / adjusted_total_steps))
                    return (final_lr + (initial_lr - final_lr) * cosine_factor) / initial_lr
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, 
                T_max=run_args["total_steps"],
                eta_min=final_lr
                )
    elif run_args["scheduler_type"] == "linear":
        if warmup_steps > 0:
            # Create a warmup + linear schedule
            def lr_lambda(step):
                if step < warmup_steps:
                    # Linear warmup from 0 to initial_lr
                    return step / warmup_steps
                else:
                    # Linear decay from initial_lr to final_lr
                    adjusted_step = step - warmup_steps
                    adjusted_total_steps = run_args["total_steps"] - warmup_steps
                    if adjusted_total_steps <= 1:
                        return final_lr / initial_lr

                    progress = adjusted_step / (adjusted_total_steps - 1)
                    end_factor = final_lr / initial_lr
                    return 1.0 + (end_factor - 1.0) * progress
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            # This provides a linear ramp from initial_lr to final_lr.
            # It can handle both increasing and decreasing LR by using LambdaLR.
            def lr_lambda(step):
                total_steps = run_args["total_steps"]
                if initial_lr == 0:
                    if final_lr != 0:
                        raise ValueError("Cannot use 'linear' scheduler for warmup from initial_lr=0, as the optimizer's base LR is 0.")
                    return 1.0  # LR is 0 and stays 0.

                if total_steps <= 1:
                    return final_lr / initial_lr

                progress = step / (total_steps - 1)
                end_factor = final_lr / initial_lr

                # Linear interpolation of the multiplicative factor
                return 1.0 + (end_factor - 1.0) * progress

            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    elif run_args["scheduler_type"] == "exponential":
        if warmup_steps > 0:
            # Create a warmup + exponential schedule
            def lr_lambda(step):
                if step < warmup_steps:
                    # Linear warmup from 0 to initial_lr
                    return step / warmup_steps
                else:
                    # Exponential decay from initial_lr to final_lr
                    adjusted_step = step - warmup_steps
                    adjusted_total_steps = run_args["total_steps"] - warmup_steps
                    gamma = (final_lr / initial_lr) ** (1 / adjusted_total_steps)
                    return (initial_lr * (gamma ** adjusted_step)) / initial_lr
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            # calculate gamma from initial and final lr
            gamma = (final_lr / initial_lr) ** (1 / run_args["total_steps"])
            scheduler = torch.optim.lr_scheduler.ExponentialLR(
                optimizer, 
                gamma=gamma
                )
    elif run_args["scheduler_type"] == "lambda":
        # Get gamma from run_args for lambda scheduler
        gamma = run_args.get("gamma", 0.1)
        if warmup_steps > 0:
            # Create a warmup + lambda schedule
            def lr_lambda(step):
                if step < warmup_steps:
                    # Linear warmup from 0 to initial_lr
                    return step / warmup_steps
                else:
                    # Original lambda schedule logic
                    adjusted_step = step - warmup_steps
                    adjusted_total_steps = run_args["total_steps"] - warmup_steps
                    steps_per_cycle = adjusted_total_steps // run_args["n_cycles"]
                    cycle = adjusted_step // steps_per_cycle
                    cycle_progress = (adjusted_step % steps_per_cycle) / steps_per_cycle
                    # Decaying peak
                    peak = initial_lr * (gamma ** cycle)
                    # Cosine decay within cycle
                    cosine = 0.5 * (1 + np.cos(np.pi * cycle_progress))
                    lr = final_lr + (peak - final_lr) * cosine
                    return lr / initial_lr  # LambdaLR expects a multiplier of the initial LR
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            def lr_lambda(step):
                cycle = step // steps_per_cycle
                cycle_progress = (step % steps_per_cycle) / steps_per_cycle
                # Decaying peak
                peak = initial_lr * (gamma ** cycle)
                # Cosine decay within cycle
                cosine = 0.5 * (1 + np.cos(np.pi * cycle_progress))
                lr = final_lr + (peak - final_lr) * cosine
                return lr / initial_lr  # LambdaLR expects a multiplier of the initial LR
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, 
                lr_lambda
                )
    else:
        raise ValueError(f"Unknown scheduler_type: {run_args['scheduler_type']}")

    return scheduler

def _drop_nonfinite_rows(data: Dict[str, np.ndarray]) -> None:
    """Drop rows with any NaN/Inf in x or y; update arrays in place and warn."""
    param_names = data["param_names"].tolist()
    target_names = data["target_names"].tolist()
    for split, x_key, y_key in (
        ("train", "x_train", "y_train"),
        ("test", "x_test", "y_test"),
    ):
        x = data[x_key]
        y = data[y_key]
        m = data.get(f"mask_{split}")
        # A masked-out target is not a label, so its value (often NaN) is ignored.
        y_bad = ~np.isfinite(y) if m is None else (~np.isfinite(y) & m)
        bad_x = (~np.isfinite(x)).any(axis=1)
        bad_y = y_bad.any(axis=1)
        bad = bad_x | bad_y
        n_bad = bad.sum()
        if n_bad > 0:
            keep = ~bad
            data[x_key] = x[keep]
            data[y_key] = y[keep]
            if m is not None:
                data[f"mask_{split}"] = m[keep]
            bad_cols_x = [param_names[j] for j in range(x.shape[1]) if np.any(~np.isfinite(x[:, j]))]
            bad_cols_y = [target_names[j] for j in range(y.shape[1]) if np.any(y_bad[:, j])]
            parts = [f"inputs: {bad_cols_x}" if bad_cols_x else "", f"targets: {bad_cols_y}" if bad_cols_y else ""]
            print(f"Dropped {n_bad} {split} rows with non-finite values ({', '.join(p for p in parts if p)}).")
    n_train = len(data["x_train"])
    n_test = len(data["x_test"])
    if n_train == 0 or n_test == 0:
        raise ValueError(
            "After dropping non-finite rows, train or test set is empty. "
            "Regenerate data with prep_shapefit_data.py."
        )
    print(f"Using {n_train} train samples, {n_test} test samples.")


def _symlog_transform(y: np.ndarray, linthresh: np.ndarray) -> np.ndarray:
    """Per-column symlog: sign(y) * log1p(|y| / linthresh)."""
    return np.sign(y) * np.log1p(np.abs(y) / linthresh)


def _symlog_inverse(y_log: np.ndarray, linthresh: np.ndarray) -> np.ndarray:
    """Inverse of _symlog_transform."""
    return np.sign(y_log) * linthresh * np.expm1(np.abs(y_log))


def standardize(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    target_names: List[str],
    log_normalize: bool = False,
    sigma_floor: float = 1e-8,
    param_names=None,
    log_inputs=(),
    y_mask_train=None,
):
    """z-score inputs and (transformed) targets on the train split's statistics.

    ``y_mask_train`` (bool, like ``y_train``) marks the label entries each row
    carries; the target statistics and normalized range then come from those
    entries alone.
    """
    log_inputs = list(log_inputs or ())
    x_train = transform_emulator_inputs(x_train, param_names, log_inputs)
    x_test = transform_emulator_inputs(x_test, param_names, log_inputs)
    y_train, y_linthresh = transform_emulator_targets_forward(
        y_train, target_names, log_normalize=log_normalize,
    )
    # Transform the test split on the TRAIN linthresh (and, below, the train z-score
    # stats). Re-deriving linthresh from y_test put the two splits on different symlog
    # scales, inflating the logged test_loss ~1.1-3.6x and making it bottom early then
    # rise -- an artifact that also corrupted the legacy --select-metric test_loss path.
    y_test, _ = transform_emulator_targets_forward(
        y_test, target_names, log_normalize=log_normalize, y_linthresh=y_linthresh,
    )

    # Use minimum sigma to avoid huge normalized values (e.g. constant columns)
    x_mu = x_train.mean(axis=0, keepdims=True)
    x_sigma = np.maximum(
        x_train.std(axis=0, keepdims=True),
        1e-6 * (x_train.max(axis=0, keepdims=True) - x_train.min(axis=0, keepdims=True)),
    ) + 1e-8
    if y_mask_train is None:
        y_mu = y_train.mean(axis=0, keepdims=True)
        y_sigma = np.maximum(
            y_train.std(axis=0, keepdims=True),
            1e-6 * (y_train.max(axis=0, keepdims=True) - y_train.min(axis=0, keepdims=True)),
        ) + 1e-8
    else:
        cols = [y_train[y_mask_train[:, j], j] for j in range(y_train.shape[1])]
        y_mu = np.array([[c.mean() for c in cols]], dtype=y_train.dtype)
        y_sigma = np.maximum(
            np.array([[c.std() for c in cols]], dtype=y_train.dtype),
            1e-6 * np.array([[c.max() - c.min() for c in cols]], dtype=y_train.dtype),
        ) + 1e-8

    x_train_n = (x_train - x_mu) / x_sigma
    x_test_n = (x_test - x_mu) / x_sigma
    y_train_n = (y_train - y_mu) / y_sigma
    y_test_n = (y_test - y_mu) / y_sigma

    # Ensure we didn't introduce NaNs or overflow (e.g. 0/0 or extreme test values)
    for name, arr in [("x_train", x_train_n), ("y_train", y_train_n), ("x_test", x_test_n), ("y_test", y_test_n)]:
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"Standardization produced non-finite values in {name}. "
                "Check for NaN/Inf in data or extreme outliers."
            )

    stats = {"x_mu": x_mu, "x_sigma": x_sigma, "y_mu": y_mu, "y_sigma": y_sigma,
             "log_normalize": log_normalize, "y_linthresh": y_linthresh,
             "sigma_floor": sigma_floor, "log_inputs": log_inputs,
             "y_train_norm_min": (y_train_n.min(axis=0) if y_mask_train is None else
                                  np.array([y_train_n[y_mask_train[:, j], j].min()
                                            for j in range(y_train_n.shape[1])])),
             "y_train_norm_max": (y_train_n.max(axis=0) if y_mask_train is None else
                                  np.array([y_train_n[y_mask_train[:, j], j].max()
                                            for j in range(y_train_n.shape[1])]))}
    return x_train_n, y_train_n, x_test_n, y_test_n, stats


def _plot_curve(path, train, test, ylabel, title, best_epoch):
    """One train/test curve on a log axis, dashed line at the saved epoch."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(np.arange(1, len(train) + 1), train, color="tab:blue", label="Train")
    ax.plot(np.arange(1, len(test) + 1), test, color="tab:orange", label="Test")
    if best_epoch:
        ax.axvline(best_epoch, color="0.4", ls="--", lw=1)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_yscale("log")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(out_dir, train_losses, test_losses, train_sigma, test_sigma,
                         best_epoch, selected_on, train_cov=None, test_cov=None,
                         train_value=None, test_value=None):
    """Write loss.png (the MSE losses), where there are sigma_ targets
    sigma_loss.png (the sigma error), where they form a sigma/rho covariance
    cov_loss.png (the cov error), and where there are no sigma_ targets (mean
    emulators) value_loss.png (the value error), train and test in the same
    colours on all. Returns the paths written.

    The MSE plot alone misleads: on tail-heavy data the test MSE is set by a
    handful of rows and goes flat early (0.5% of LRG1's v4 test rows carry 94% of
    it), while the cov, sigma and value errors -- medians, so those rows cannot
    dominate them -- keep improving, and one of them picks model_best.pt by default.
    The dashed line marks the saved epoch. The sigma error ignores rho; the cov error
    scores sigma and rho together (util.emulator_covariance_error).
    """
    title = f"NN Training (saved epoch {best_epoch}, selected on {selected_on})"
    paths = [os.path.join(out_dir, "loss.png")]
    _plot_curve(paths[0], train_losses, test_losses, "MSE loss (standardized)", title, best_epoch)
    if test_sigma:
        paths.append(os.path.join(out_dir, "sigma_loss.png"))
        _plot_curve(paths[1], train_sigma, test_sigma,
                    "sigma error: median |log10(pred/true)|, sigma_*", title, best_epoch)
    if test_cov:
        paths.append(os.path.join(out_dir, "cov_loss.png"))
        _plot_curve(paths[-1], train_cov, test_cov,
                    "cov error: median |log10 eig(C_true^-1 C_pred)| / 2", title, best_epoch)
    if test_value:
        paths.append(os.path.join(out_dir, "value_loss.png"))
        _plot_curve(paths[-1], train_value, test_value,
                    "value error: median |pred - true| / IQR(train)", title, best_epoch)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ShapeFit emulator NN.")
    parser.add_argument(
        "--analysis",
        type=str,
        default="shapefit",
        help="Analysis type: 'shapefit' or 'bao'.",
    )
    parser.add_argument(
        "--quantity",
        type=str,
        default="mean",
        help="Which generator's labels to train on -- it selects the data path "
             "segment and must match what wrote it. shapefit: 'mean', "
             "or 'covar' (in DESI's fiducial coordinates). bao: 'config' or "
             "'fourier' (the two covariance frames, the generator's --space; "
             "'fourier' is in DESI's fiducial coordinates), 'lya' (--space lya, "
             "the Lya_QSO forest forecast), plus legacy 'covar'. "
             "Recorded in the checkpoint so eval.py resolves the matching "
             "ground truth; the frames carry the same target contract, so a "
             "mismatch does not raise, it just scores against the wrong "
             "observable.",
    )
    parser.add_argument(
        "--cosmo-model",
        type=str,
        default="base",
        choices=["base", "base_w", "base_w_wa", "base_omegak", "base_omegak_w_wa"],
        help="Cosmology model defining the parameter set (affects data path). Default: 'base'.",
    )
    parser.add_argument(
        "--data-release",
        type=str,
        default=None,
        choices=["dr1", "dr2"],
        help="DESI release subdir in the data path (bao: {data_release}/{cosmo_model}/"
             "{quantity}). Omit for analyses without a data_release split (e.g. shapefit).",
    )
    parser.add_argument(
        "--nn-model",
        type=str,
        default=None,
        help=(
            "YAML top-level key in {analysis}/model_config.yaml for NN hyperparameters and "
            "architecture. If omitted, uses --cosmo-model as the key; if that key is missing "
            "but a 'default' entry exists, uses 'default' (see shapefit/model_config.yaml)."
        ),
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="latest",
        help="Data directory: full path, or name within {analysis}/{cosmo_model}/{quantity}/ "
             "(e.g. 'v3', 'v3_log_N_tracers_inv_exp_Om_hrdrag_scaled'), or 'latest' for most recent v{N}.",
    )
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--patience", type=int, default=0,
                        help="Early stopping patience (epochs without improvement in the selection "
                             "metric). 0 = disabled.")
    parser.add_argument(
        "--select-metric",
        type=str,
        default="cov",
        choices=["cov", "sigma", "value", "test_loss", "phys"],
        help="Metric used to pick the deployed best checkpoint. 'cov' (default) = median over "
             "the detectable subset (every true sigma < --select-detect-cap) of the covariance "
             "error (util.emulator_covariance_error): the sigma and rho targets scored together "
             "as one matrix, as a log10 ratio. 'sigma' = mean over sigma targets of the median "
             "|log10(pred/true)| on the same subset; blind to rho. Both are robust to the "
             "non-detection tail, penalise multiplicative bias, and are logged every epoch "
             "whichever selects. 'value' = mean over targets of the median |pred - true| divided "
             "by that target's interquartile range in the training labels (physical units), over "
             "every test row: the metric for value targets such as the ShapeFit mean "
             "(qiso, qap, f_sigmar, m), robust to the extreme-label rows that set their test MSE. "
             "Where the targets are not a sigma/rho covariance, 'cov' falls back to 'sigma', "
             "and 'sigma' to 'value' where there are no sigma targets; "
             "the metric actually used is logged as the 'selected_on' param. 'test_loss' = raw "
             "symlog MSE (legacy; can deploy a physically biased checkpoint whose symlog loss "
             "happens to be lowest). 'phys' is an alias for 'sigma'.",
    )
    parser.add_argument(
        "--select-detect-cap",
        type=float,
        default=100.0,
        help="Upper cap on true sigma for the 'cov' and 'sigma' metrics. Samples above this are in "
             "the data-starved non-detection tail and are excluded from checkpoint selection.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mlflow-exp",
        type=str,
        default="default",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="MLflow run name for easier identification.",
    )
    parser.add_argument("--log-normalize", action="store_true",
                        help="Apply symlog transform to targets before z-score standardization.")
    parser.add_argument("--log-inputs", nargs="+", default=None, metavar="PARAM",
                        help="Inputs to take the log of before standardization (e.g. "
                             "N_tracers for wide-N datasets). Recorded in the checkpoint "
                             "so every consumer applies the same transform. Default: the "
                             "config's log_inputs, else none.")
    parser.add_argument("--log-batch-metrics", action="store_true",
                        help="Log per-batch train/test loss to MLflow. Off by default "
                             "(adds ~25%% wall time); per-epoch metrics are always logged.")
    parser.add_argument("--eval-atol", type=float, default=2e-3,
                        help="Absolute tolerance for evaluation.")
    parser.add_argument("--eval-rtol", type=float, default=2e-3,
                        help="Relative tolerance for evaluation.")
    parser.add_argument("--eval-drift-samples", type=int, default=40,
                        help="After training, re-label this many held-out rows with the current "
                             "generator to check the dataset has not gone stale against pipeline "
                             "changes. 0 disables. Default: 40.")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip post-training Fisher ground-truth evaluation.")
    parser.add_argument(
        "--tracer-bin",
        dest="tracer_bin",
        type=str,
        default=None,
        choices=TRACER_TYPE_CHOICES,
        help="DESI tracer bin (e.g. BGS, LRG1). Loads {name}_train/test.npz if present; sets eval priors / z.",
    )
    args = parser.parse_args()
    if args.select_metric == "phys":
        print("--select-metric phys is an alias for 'sigma'; using 'sigma'.")
        args.select_metric = "sigma"

    # Load training config from {analysis}/model_config.yaml. Keys are arbitrary (e.g. scaled_base);
    # use --nn-model to pick one. If --nn-model is omitted, try --cosmo-model, then optional "default".
    _here = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(_here, args.analysis, "model_config.yaml")
    with open(config_path) as f:
        all_model_configs = yaml.safe_load(f)
    requested = args.nn_model if args.nn_model is not None else args.cosmo_model
    if requested in all_model_configs:
        config_key = requested
    elif args.nn_model is None and "default" in all_model_configs:
        config_key = "default"
        print(
            f"No YAML entry '{requested}' in {config_path}; using 'default' for NN hyperparameters."
        )
    else:
        raise ValueError(
            f"No training config for nn model key '{requested}' in {config_path}. "
            f"Available: {list(all_model_configs.keys())}"
        )
    model_cfg = all_model_configs[config_key]
    architecture = model_cfg.get("architecture", "resnet")
    # The network's shape, under whatever names the architecture's constructor
    # takes. train.py passes it through without reading it, so a new architecture
    # needs a registry entry and a YAML block, never an edit here.
    if "model" not in model_cfg:
        raise ValueError(
            f"{config_path}:{config_key} has no 'model:' block. The shape keys moved "
            "under it (e.g. model: {width: 24, n_blocks: 6, expand: 4, dropout: 0.0}).")
    model_kwargs = dict(model_cfg["model"])
    print(f"Loaded training config for {args.analysis}/{config_key} (architecture={architecture}): {model_cfg}")

    root_data_dir = get_default_save_path(analysis=args.analysis, quantity=args.quantity, cosmo_model=args.cosmo_model, data_release=args.data_release)

    # Resolve data path
    if os.path.isabs(args.data_dir) and os.path.isdir(args.data_dir):
        data_path = args.data_dir
    elif args.data_dir == "latest":
        version = _next_version(root_data_dir) - 1
        if version < 1:
            raise FileNotFoundError(
                f"No training data versions found in {root_data_dir}. "
                "Run the appropriate prep script first."
            )
        data_path = os.path.join(root_data_dir, f"v{version}")
    else:
        data_path = os.path.join(root_data_dir, args.data_dir)
    print(f"Using {args.analysis}/{args.cosmo_model}/{args.quantity} training data: {data_path}")

    # Set up MLflow tracking
    scratch = os.environ.get("SCRATCH", os.path.expanduser("~"))
    mlflow_tracking_uri = util_mlflow_tracking_uri(args.analysis)
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(args.mlflow_exp)
    mlflow.start_run(run_name=args.run_name)
    active_run = mlflow.active_run()
    mlflow_run_id = active_run.info.run_id
    for k, v in _git_provenance().items():
        mlflow.set_tag(k, v)
    artifacts_dir = os.path.join(
        util_mlflow_tracking_dir(args.analysis),
        active_run.info.experiment_id, active_run.info.run_id, "artifacts"
    )
    os.makedirs(artifacts_dir, exist_ok=True)

    # Tee stdout/stderr to a log file in the artifacts directory
    log_file = os.path.join(artifacts_dir, "train.log")
    class _Tee:
        def __init__(self, *streams):
            self.streams = streams
        def write(self, data):
            for s in self.streams:
                s.write(data)
                s.flush()
        def flush(self):
            for s in self.streams:
                s.flush()
    _log_fh = open(log_file, "w")
    sys.stdout = _Tee(sys.__stdout__, _log_fh)
    sys.stderr = _Tee(sys.__stderr__, _log_fh)

    print(f"Data: {data_path}")
    print(f"MLflow tracking URI: {mlflow_tracking_uri}")
    print(f"MLflow run ID: {mlflow_run_id}")
    print(f"Artifacts: {artifacts_dir}")
    print(f"Log file: {log_file}")

    # Resolve log_normalize (CLI flag OR per-config YAML default) before logging so
    # the recorded value is the effective one and the two loops below can't collide.
    args.log_normalize = bool(args.log_normalize or model_cfg.get("log_normalize", False))
    if args.log_inputs is None:
        args.log_inputs = list(model_cfg.get("log_inputs") or [])

    # Log parameters immediately after starting run (same pattern as train.py).
    # Skip model_cfg keys already logged from args (e.g. log_normalize) to avoid
    # MLflow "changing param value" errors on duplicate keys.
    for key, value in vars(args).items():
        mlflow.log_param(key, value)
    for key, value in model_cfg.items():
        if key in vars(args) or key == "model":
            continue
        mlflow.log_param(key, value)
    # Flat, under the architecture's own names, so a sweep can group by them;
    # plus the whole thing as one label, since a flat param does not say which
    # of a run's params are the model's.
    for key, value in model_kwargs.items():
        mlflow.log_param(key, value)
    mlflow.log_param("model", model_label(architecture, model_kwargs))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = load_data(data_path, tracer_bin=args.tracer_bin)
    # scale_data.py may have rewritten this dataset with y multiplied by a function
    # of the inputs. The net then learns the SCALED target, so every comparison
    # against physical units -- the 'sigma' and 'cov' metrics here, everything in
    # eval.py -- has to divide the factor back out. Carried in the checkpoint so
    # eval.py cannot be run without it.
    scale_expressions = load_scale_expressions(data_path)
    if scale_expressions:
        print(f"Training data is scaled: y *= {' * '.join(scale_expressions)} "
              f"(divided back out for physical metrics)")
    # scale_data.py --sigma-cap: the sigma_* labels of near-non-detection rows were
    # brought down to a cap. Carried in the checkpoint (this tracer's reference
    # count only) so a consumer knows any sigma at the cap means "unconstrained".
    sigma_cap = load_sigma_cap(data_path)
    if sigma_cap is not None:
        n_ref = sigma_cap.get("n_ref", {})
        sigma_cap = {k: v for k, v in sigma_cap.items() if k != "n_ref"}
        sigma_cap["n_ref"] = n_ref.get(args.tracer_bin) if args.tracer_bin else None
        print(f"Training labels are sigma-capped at {sigma_cap['value']:g} "
              f"(sigma * sqrt(N / {sigma_cap['n_ref']}))")
    # log_normalize already resolved (CLI flag OR per-config YAML default) and stored
    # back into args before MLflow logging above. Configs whose raw targets span many
    # decades (e.g. dr1_base_omegak_w_wa_config) set `log_normalize: true` in the YAML
    # so the symlog transform can't be forgotten.
    target_names = data["target_names"].tolist()
    x_train, y_train, x_test, y_test, stats = standardize(
        data["x_train"], data["y_train"], data["x_test"], data["y_test"],
        target_names=target_names,
        log_normalize=args.log_normalize,
        param_names=data["param_names"],
        log_inputs=args.log_inputs,
        y_mask_train=data["mask_train"],
    )
    # Which label entries each row carries (all of them unless the dataset says
    # otherwise), as floats for the loss.
    masked = data["mask_train"] is not None
    m_train = (data["mask_train"] if masked else np.ones_like(y_train, bool)).astype(np.float32)
    m_test = (data["mask_test"] if masked else np.ones_like(y_test, bool)).astype(np.float32)
    if masked:
        print(f"Masked targets: {int(m_train.sum())}/{m_train.size} train label entries carried")
    if args.log_inputs:
        print(f"Log inputs: {args.log_inputs}")

    # Data feed: keep the whole (standardized) set GPU-resident and minibatch via an
    # index permutation (no per-batch host->device copies) when it fits in GPU memory;
    # otherwise fall back to a CPU DataLoader. The resident path is ~2.5x faster for
    # these small emulators (per-batch H2D + DataLoader overhead dominates; see
    # autoresearch/dev/bench_train.py). Behaviour-neutral on the trained model.
    batch_size = model_cfg["batch_size"]
    n_train, n_test = len(x_train), len(x_test)

    def _fits_on_gpu(*arrays, margin=0.5):
        if device.type != "cuda":
            return False
        try:
            free, _ = torch.cuda.mem_get_info()
        except Exception:
            return False
        return sum(a.nbytes for a in arrays) < margin * free

    gpu_resident = _fits_on_gpu(x_train, y_train, x_test, y_test, m_train, m_test)
    if gpu_resident:
        _Xtr = torch.from_numpy(x_train).to(device)
        _Ytr = torch.from_numpy(y_train).to(device)
        _Mtr = torch.from_numpy(m_train).to(device)
        _Xte = torch.from_numpy(x_test).to(device)
        _Yte = torch.from_numpy(y_test).to(device)
        _Mte = torch.from_numpy(m_test).to(device)
        batches_per_epoch = (n_train + batch_size - 1) // batch_size

        def train_batches():
            perm = torch.randperm(n_train, device=device)
            for st in range(0, n_train, batch_size):
                idx = perm[st:st + batch_size]
                yield _Xtr[idx], _Ytr[idx], _Mtr[idx]
        print(f"Data feed: GPU-resident index-permutation (fast path), device={device}.")
    else:
        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train),
                          torch.from_numpy(m_train)),
            batch_size=batch_size, shuffle=True)
        test_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_test), torch.from_numpy(y_test),
                          torch.from_numpy(m_test)),
            batch_size=batch_size, shuffle=False)
        batches_per_epoch = len(train_loader)

        def train_batches():
            for xb, yb, mb in train_loader:
                yield xb.to(device), yb.to(device), mb.to(device)
        print("Data feed: CPU DataLoader (fallback path, dataset too large for GPU).")

    in_dim = x_train.shape[1]
    out_dim = y_train.shape[1]
    model = build_model(
        analysis=args.analysis,
        architecture=architecture,
        in_dim=in_dim,
        out_dim=out_dim,
        **model_kwargs,
    ).to(device)

    lr = model_cfg["lr"]
    final_lr = lr * model_cfg.get("final_lr_frac", 0.01)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=model_cfg.get("weight_decay", 1e-5))
    _mse = nn.MSELoss()

    def loss_fn(pred, y, m):
        """MSE over the label entries the rows carry (all of them, unless masked)."""
        if not masked:
            return _mse(pred, y)
        return ((pred - y) ** 2 * m).sum() / m.sum().clamp_min(1.0)

    total_steps = args.epochs * batches_per_epoch
    scheduler = create_scheduler(opt, {
        "total_steps": total_steps,
        "n_cycles": model_cfg.get("lr_restarts", 1),
        "initial_lr": lr,
        "final_lr": final_lr,
        "scheduler_type": model_cfg.get("scheduler_type", "lambda"),
        "warmup_fraction": model_cfg.get("warmup_fraction", 0.0),
        "gamma": model_cfg.get("lr_gamma", 1.0),
    })
    print(f"Scheduler: {model_cfg.get('scheduler_type', 'lambda')}, total_steps={total_steps}, "
          f"initial_lr={lr}, final_lr={final_lr}")

    train_losses = []
    test_losses = []
    # sigma and cov error per epoch on both splits, for the error plots (the test
    # cov error is also what selects model_best.pt by default)
    train_sigma = []
    test_sigma = []
    train_cov = []
    test_cov = []
    train_value = []
    test_value = []
    global_step = 0
    best_score = float("inf")
    best_test_loss = float("inf")
    best_state_dict = None
    best_epoch = 0
    epochs_without_improvement = 0

    # Indices of sigma_ targets used by the 'sigma' selection metric.
    _sigma_target_idx = [j for j, t in enumerate(target_names) if t.startswith("sigma")]
    # Each set of rows that carries the same targets: (its target columns, a row
    # mask per split, whether those targets form a sigma/rho covariance). One
    # group, every column, when nothing is masked.
    _carried = {"train": m_train.astype(bool), "test": m_test.astype(bool)}
    _patterns = []
    for pat in np.unique(np.concatenate([_carried["train"], _carried["test"]]), axis=0):
        cols = np.flatnonzero(pat)
        rows = {sp: (mk == pat).all(axis=1) for sp, mk in _carried.items()}
        has_cov = covariance_layout([target_names[c] for c in cols]) is not None
        _patterns.append((cols, rows, has_cov))
    # Whether the targets form the sigma/rho covariance the 'cov' metric scores.
    _has_cov = any(p[2] for p in _patterns)
    if args.select_metric == "cov" and not _has_cov:
        print(f"Targets {target_names} are not a sigma/rho covariance; selecting on 'sigma'.")
        args.select_metric = "sigma"
    if args.select_metric == "sigma" and not _sigma_target_idx:
        print(f"Targets {target_names} have no sigma_; selecting on 'value'.")
        args.select_metric = "value"
    mlflow.log_param("selected_on", args.select_metric)

    def _physical_scores(model, split="test"):
        """`(sigma, cov, cov_not_pd)` on the detectable subset (true sigma < cap).

        sigma: mean over sigma targets of the median |log10(pred/true)|. Robust to the
        non-detection tail (true sigma huge, unlearnable) and, unlike the raw symlog MSE,
        directly penalises a multiplicative bias in the predicted sigma. None if there are
        no sigma targets so the caller can fall back to the test loss.

        cov: median of `emulator_covariance_error` over the rows whose every true sigma is
        below the cap -- the sigma and rho targets scored as one matrix, in the same
        log10-ratio units. cov_not_pd: how many of those rows predict a matrix that is not
        positive definite (they score inf). Both None when the targets are not a covariance.

        `split="train"` scores the training set the same way, for the plots only.
        """
        if not _sigma_target_idx:
            return None, None, None
        x_n = x_train if split == "train" else x_test
        model.eval()
        with torch.no_grad():
            yhn = model(torch.from_numpy(x_n).to(device)).cpu().numpy()
        # Physical units on BOTH sides. The log-ratio is itself scale-invariant, but
        # `select_detect_cap` is an absolute threshold: left in scaled units it would
        # select a different subset, making this score incomparable between a scaled
        # and an unscaled run of the same underlying data.
        yhat = decode_and_unscale(
            yhn, stats["y_mu"], stats["y_sigma"], target_names,
            log_normalize=stats["log_normalize"], y_linthresh=stats["y_linthresh"],
            scale_expressions=scale_expressions,
            x_raw=data[f"x_{split}"], param_names=data["param_names"],
        )
        ytrue = unscale_targets(data[f"y_{split}"], scale_expressions, data[f"x_{split}"],
                                data["param_names"], target_names)
        per_target = []
        for j in _sigma_target_idx:
            yt = ytrue[:, j]
            mask = (yt < args.select_detect_cap) & _carried[split][:, j]
            if not mask.any():
                continue
            logratio = np.abs(
                np.log10(np.clip(yhat[mask, j], 1e-12, None))
                - np.log10(np.clip(yt[mask], 1e-12, None))
            )
            per_target.append(float(np.median(logratio)))
        sigma = float(np.mean(per_target)) if per_target else None
        if not _has_cov:
            return sigma, None, None
        errs = []
        for cols, pat_rows, has_cov in _patterns:
            if not has_cov:
                continue
            names = [target_names[c] for c in cols]
            sig = [c for c in cols if target_names[c].startswith("sigma")]
            rows = pat_rows[split] & (ytrue[:, sig] < args.select_detect_cap).all(axis=1)
            errs.append(emulator_covariance_error(
                yhat[rows][:, cols], ytrue[rows][:, cols], names))
        err = np.concatenate(errs) if errs else np.empty(0)
        err = err[~np.isnan(err)]
        if not err.size:
            return sigma, None, None
        return sigma, float(np.median(err)), int(np.isinf(err).sum())

    # Per-target interquartile range of the physical training labels: the 'value'
    # metric's unit. A quantile, so the extreme-label rows do not set it.
    _y_train_phys = unscale_targets(data["y_train"], scale_expressions, data["x_train"],
                                    data["param_names"], target_names)
    _value_iqr = np.array([np.subtract(*np.percentile(
        _y_train_phys[_carried["train"][:, j], j], [75, 25])) for j in range(len(target_names))])
    _value_iqr = np.where(_value_iqr > 0, _value_iqr, 1.0)

    def _value_score(model, split="test"):
        """Mean over targets of the median |pred - true| / IQR(train), physical units.

        Scores every row of the split; the median keeps the extreme-label rows (true
        values orders of magnitude outside the bulk) from setting it, as they set the
        test MSE. Scale-free per target, and well defined for targets that cross zero
        (ShapeFit m), where a relative error is not.
        """
        x_n = x_train if split == "train" else x_test
        model.eval()
        with torch.no_grad():
            yhn = model(torch.from_numpy(x_n).to(device)).cpu().numpy()
        yhat = decode_and_unscale(
            yhn, stats["y_mu"], stats["y_sigma"], target_names,
            log_normalize=stats["log_normalize"], y_linthresh=stats["y_linthresh"],
            scale_expressions=scale_expressions,
            x_raw=data[f"x_{split}"], param_names=data["param_names"],
        )
        ytrue = _y_train_phys if split == "train" else unscale_targets(
            data["y_test"], scale_expressions, data["x_test"], data["param_names"], target_names)
        absdev = np.where(_carried[split], np.abs(yhat - ytrue), np.nan)
        return float(np.mean(np.nanmedian(absdev, axis=0) / _value_iqr))

    ckpt_dir = os.path.join(artifacts_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    def _make_payload(state_dict, epoch=None, test_loss=None):
        payload = {
            # kind="network", output="absolute": what this file is and how a
            # consumer applies its outputs (util.NETWORK_CHECKPOINT_IDENTITY).
            **NETWORK_CHECKPOINT_IDENTITY,
            "state_dict": state_dict,
            "x_mu": torch.from_numpy(stats["x_mu"]),
            "x_sigma": torch.from_numpy(stats["x_sigma"]),
            "y_mu": torch.from_numpy(stats["y_mu"]),
            "y_sigma": torch.from_numpy(stats["y_sigma"]),
            "log_normalize": stats["log_normalize"],
            # Inputs log-transformed before x_mu/x_sigma; consumers go through
            # util.standardize_emulator_inputs. Absent on older checkpoints.
            "log_inputs": stats["log_inputs"],
            # The raw-unit box the training inputs span, per param_names column.
            # Consumers read the trained domain from here (e.g. bedcosmo clamps
            # N_tracers to its floor) instead of inverting x_mu/x_sigma, which
            # only recovers the box for a uniform draw.
            "x_train_min": torch.from_numpy(np.asarray(data["x_train"].min(axis=0))),
            "x_train_max": torch.from_numpy(np.asarray(data["x_train"].max(axis=0))),
            # The normalized training labels' range, per target. util.load_model
            # clamps the network's output to it (plus a margin), so a prediction
            # can never decode to a value far outside anything it was trained on.
            "y_train_norm_min": torch.from_numpy(np.asarray(stats["y_train_norm_min"])),
            "y_train_norm_max": torch.from_numpy(np.asarray(stats["y_train_norm_max"])),
            "sigma_floor": stats["sigma_floor"],
            "y_linthresh": torch.from_numpy(stats["y_linthresh"]) if stats["y_linthresh"] is not None else None,
            "param_names": data["param_names"].tolist(),
            "target_names": data["target_names"].tolist(),
            # Constructor kwargs for `architecture`; util.load_model
            # passes them straight back, so consumers never name them.
            "model_kwargs": model_kwargs,
            "cosmo_model": args.cosmo_model,
            "nn_model": config_key,
            "architecture": architecture,
            "analysis": args.analysis,
            # Records the ground-truth generator this model was trained against so eval
            # can auto-select it instead of defaulting to the wrong ('covar') pipeline.
            "quantity": args.quantity,
            # The coordinates of a coordinate quantity (bao fourier*, shapefit
            # covar*), so a checkpoint names them explicitly
            # (util.check_checkpoint_coords); None otherwise.
            "coords": quantity_coords(args.analysis, args.quantity),
            # The scale_data.py recipe this dataset was rewritten with, so eval.py
            # can invert it and score the model in physical units. Empty = unscaled.
            "scale_expressions": list(scale_expressions),
            # scale_data.py --sigma-cap applied to the labels, or None: a sigma at
            # the cap means the forecast is effectively unconstrained there.
            "sigma_cap": sigma_cap,
            # Records WHICH dataset this was trained on, so eval.py can find the
            # matching held-out test split without being told. Without these it has
            # to regenerate ground truth live (minutes) to score a model whose own
            # test split is sitting on disk.
            "data_release": getattr(args, "data_release", None),
            "data_path": data_path,
            "data_dir": os.path.basename(os.path.normpath(data_path)),
        }
        if epoch is not None:
            payload["epoch"] = epoch
        if test_loss is not None:
            payload["test_loss"] = test_loss
        return payload

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        max_batch_loss = 0.0
        for xb, yb, mb in train_batches():
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb, mb)
            batch_loss = loss.item()
            if not np.isfinite(batch_loss):
                raise RuntimeError(
                    f"NaN/Inf loss at epoch {epoch}. "
                    "Check that prepped data has no NaN/Inf (run with --data-path and inspect or regenerate with prep_data.py)."
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=model_cfg.get("grad_clip", 1.0))
            opt.step()
            scheduler.step()
            global_step += 1
            if args.log_batch_metrics:
                mlflow.log_metric("batch_train_loss", batch_loss, step=global_step)
            train_loss += batch_loss * xb.size(0)
            if batch_loss > max_batch_loss:
                max_batch_loss = batch_loss
        epoch_train_loss = train_loss / n_train

        model.eval()
        with torch.no_grad():
            if gpu_resident:
                # one vectorized forward on the resident test set == overall test MSE
                epoch_test_loss = loss_fn(model(_Xte), _Yte, _Mte).item()
            else:
                test_loss = 0.0
                for xb, yb, mb in test_loader:
                    xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
                    batch_test = loss_fn(model(xb), yb, mb).item()
                    global_step += 1
                    if args.log_batch_metrics:
                        mlflow.log_metric("batch_test_loss", batch_test, step=global_step)
                    test_loss += batch_test * xb.size(0)
                epoch_test_loss = test_loss / n_test

        if not np.isfinite(epoch_train_loss) or not np.isfinite(epoch_test_loss):
            raise RuntimeError(
                f"NaN/Inf MSE at epoch {epoch}. "
                "Data may contain non-finite values or learning rate may be too high; try --lr 1e-3 or smaller."
            )
        train_losses.append(epoch_train_loss)
        test_losses.append(epoch_test_loss)
        mlflow.log_metric("epoch_train_loss", epoch_train_loss, step=epoch)
        mlflow.log_metric("epoch_test_loss", epoch_test_loss, step=epoch)
        mlflow.log_metric("max_batch_loss", max_batch_loss, step=epoch)
        mlflow.log_metric("lr", opt.param_groups[0]["lr"], step=epoch)
        if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs:
            print(f"epoch={epoch:4d} train_mse={epoch_train_loss:.6e} test_mse={epoch_test_loss:.6e}")

        # Track best model and early stopping. The selection metric decides which checkpoint
        # is deployed: 'cov' (default) and 'sigma' minimise a physical median log10 ratio --
        # of the whole sigma/rho covariance, or of the sigmas alone -- so a checkpoint with
        # low symlog MSE but a biased sigma (e.g. an undertrained isotropic tracer) is not
        # deployed; 'value' is the median-based error for targets without sigma_ (the
        # ShapeFit mean); 'test_loss' is the legacy raw-MSE behaviour.
        sigma_score, cov_score, cov_not_pd = _physical_scores(model)
        value_score = None
        if not _sigma_target_idx:
            value_score = _value_score(model)
            train_value.append(_value_score(model, "train"))
            test_value.append(value_score)
            mlflow.log_metric("epoch_value_score", value_score, step=epoch)
            mlflow.log_metric("epoch_train_value_score", train_value[-1], step=epoch)
        if args.select_metric == "sigma":
            current_score = sigma_score if sigma_score is not None else epoch_test_loss
        elif args.select_metric == "cov":
            current_score = cov_score if cov_score is not None else epoch_test_loss
        elif args.select_metric == "value":
            current_score = value_score if value_score is not None else _value_score(model)
        else:
            current_score = epoch_test_loss
        if sigma_score is not None:
            train_sigma_score, train_cov_score, train_cov_not_pd = _physical_scores(model, "train")
            mlflow.log_metric("epoch_sigma_score", sigma_score, step=epoch)
            mlflow.log_metric("epoch_train_sigma_score", train_sigma_score, step=epoch)
            train_sigma.append(train_sigma_score)
            test_sigma.append(sigma_score)
            if cov_score is not None and train_cov_score is not None:
                mlflow.log_metric("epoch_cov_score", cov_score, step=epoch)
                mlflow.log_metric("epoch_train_cov_score", train_cov_score, step=epoch)
                mlflow.log_metric("epoch_cov_not_pd", cov_not_pd, step=epoch)
                mlflow.log_metric("epoch_train_cov_not_pd", train_cov_not_pd, step=epoch)
                train_cov.append(train_cov_score)
                test_cov.append(cov_score)

        if current_score < best_score:
            best_score = current_score
            best_test_loss = epoch_test_loss
            best_epoch = epoch
            best_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save(_make_payload(best_state_dict, epoch=epoch, test_loss=epoch_test_loss),
                       os.path.join(ckpt_dir, "model_best.pt"))
            print(f"  Saved best model ({args.select_metric} score: {best_score:.6e}, "
                  f"test loss: {epoch_test_loss:.6e}, epoch {epoch})")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Periodic checkpoint every 2000 epochs
        if epoch % 2000 == 0:
            state = {k: v.clone() for k, v in model.state_dict().items()}
            torch.save(_make_payload(state, epoch=epoch, test_loss=epoch_test_loss),
                       os.path.join(ckpt_dir, f"model_epoch_{epoch}.pt"))
            print(f"  Saved checkpoint: model_epoch_{epoch}.pt")

        if args.patience > 0 and epochs_without_improvement >= args.patience:
            print(f"Early stopping at epoch {epoch} (no {args.select_metric} improvement for "
                  f"{args.patience} epochs). Best: epoch {best_epoch}, {args.select_metric} score "
                  f"{best_score:.6e}, test loss {best_test_loss:.6e}")
            break

    # Save final model as model_latest.pt
    final_epoch = len(train_losses)
    final_test_loss = test_losses[-1] if test_losses else None
    model_latest_path = os.path.join(ckpt_dir, "model_latest.pt")
    torch.save(_make_payload({k: v.clone() for k, v in model.state_dict().items()},
                             epoch=final_epoch, test_loss=final_test_loss),
               model_latest_path)
    print(f"Saved model_latest.pt (epoch {final_epoch})")

    # Evaluate using best model
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
        print(f"Restored best model (epoch {best_epoch}, {args.select_metric} score "
              f"{best_score:.6e}, test loss {best_test_loss:.6e})")

    model.eval()
    with torch.no_grad():
        yhat_n = model(torch.from_numpy(x_test).to(device)).cpu().numpy()
    # Physical units, so these are comparable against a run trained on the same
    # data without scaling (see _physical_scores).
    yhat = decode_and_unscale(
        yhat_n,
        stats["y_mu"],
        stats["y_sigma"],
        target_names,
        log_normalize=stats["log_normalize"],
        y_linthresh=stats["y_linthresh"],
        scale_expressions=scale_expressions,
        x_raw=data["x_test"],
        param_names=data["param_names"],
    )
    y_test_phys = unscale_targets(data["y_test"], scale_expressions, data["x_test"],
                                  data["param_names"], target_names)
    dev = np.where(_carried["test"], yhat - y_test_phys, np.nan)
    mae = np.nanmean(np.abs(dev), axis=0)
    rms = np.sqrt(np.nanmean(dev ** 2, axis=0))
    target_names = data["target_names"].tolist()

    print("Per-target metrics on test set (best model):")
    for i, name in enumerate(target_names):
        print(f"  {name:10s}  MAE={mae[i]:.6e}  RMSE={rms[i]:.6e}")
        mlflow.log_metric(f"mae_{name}", mae[i])
        mlflow.log_metric(f"rmse_{name}", rms[i])

    # The saved model's covariance error on its test split, whichever metric chose it.
    _, best_cov, best_cov_not_pd = _physical_scores(model)
    if best_cov is not None:
        print(f"  covariance error: {best_cov:.6e} (median log10 ratio), "
              f"{best_cov_not_pd} test rows not positive definite")
        mlflow.log_metric("cov_score", best_cov)
        mlflow.log_metric("cov_not_pd", best_cov_not_pd)
    if not _sigma_target_idx:
        best_value = _value_score(model)
        print(f"  value error: {best_value:.6e} (mean over targets of median |pred - true| / IQR)")
        mlflow.log_metric("value_score", best_value)

    selected_on = "test MSE" if args.select_metric == "test_loss" else args.select_metric
    for path in plot_training_curves(
            artifacts_dir, train_losses, test_losses,
            train_sigma or None, test_sigma or None, best_epoch, selected_on,
            train_cov=train_cov or None, test_cov=test_cov or None,
            train_value=train_value or None, test_value=test_value or None):
        print(f"Saved loss plot to: {path}")

    train_params: Dict[str, Any] = {
        "data_path": data_path,
        "epochs": args.epochs,
        "seed": args.seed,
        "in_dim": int(in_dim),
        "out_dim": int(out_dim),
        "param_names": data["param_names"].tolist(),
        "target_names": target_names,
        **model_cfg,
    }
    # Log data-dependent params that weren't available at startup
    mlflow.log_param("in_dim", int(in_dim))
    mlflow.log_param("out_dim", int(out_dim))
    mlflow.log_param("param_names", ", ".join(data["param_names"].tolist()))
    mlflow.log_param("target_names", ", ".join(target_names))
    mlflow.log_param("scale_expressions", ", ".join(scale_expressions) or "none")
    mlflow.log_param("sigma_cap", sigma_cap["value"] if sigma_cap else "none")

    train_params_path = os.path.join(artifacts_dir, "train_params.yaml")
    with open(train_params_path, "w") as f:
        yaml.safe_dump(train_params, f, default_flow_style=False, sort_keys=False)
    print(f"Saved training params to: {train_params_path}")

    # Run evaluation using best model
    best_model_path = os.path.join(ckpt_dir, "model_best.pt")
    if not args.skip_eval:
        print("\nRunning evaluation...")
        run_eval(
            best_model_path,
            save_path=artifacts_dir,
            analysis=args.analysis,
            quantity=args.quantity,
            # Score on the model's own held-out split: same prior, same LHS
            # sampler, same generator, unseen in training -- so statistically
            # equivalent to fresh draws, but 2x the rows and seconds instead of
            # ~35 min. drift_samples spends a few live evaluations on the one
            # question the stored split cannot answer.
            source="test-split",
            drift_samples=args.eval_drift_samples,
            n_samples=1000,
            atol=args.eval_atol,
            rtol=args.eval_rtol,
            tracer_bin=args.tracer_bin,
        )
    else:
        print("\nSkipping evaluation (--skip-eval).")

    # Deployment is NOT done here. train.py produces a run; choosing which run goes
    # live is a separate, later decision -- see deploy.py. Coupling them meant every
    # experiment overwrote models/ (the path derives from --data-dir alone, so it
    # carries no architecture or seed), which is why one campaign left 60 stray
    # deploy directories against 2 real ones, and why a smoke test could destroy a
    # deployed emulator.
    print(f"Best model saved to run artifacts; deploy it with:\n"
          f"  python deploy.py --run-id {mlflow_run_id}")

    mlflow.end_run()
    print(f"MLflow run completed: {mlflow_run_id}")
    print(f"Artifacts: {artifacts_dir}")


if __name__ == "__main__":
    main()

