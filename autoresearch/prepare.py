"""
Fixed data preparation for cosmological emulator autoresearch.
Loads training data, standardizes it, and provides evaluation utilities.

This file is READ-ONLY for the AI agent DURING A SEARCH -- an agent must not
tune the metric it is being judged on. Maintenance fixes to make it match
production are a separate, reviewed change (this is one).

Usage:
    python prepare.py          # verify data exists and print stats
"""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

# The production target transform, imported rather than reimplemented. The
# sandbox previously carried its own copy that handled only sigma_ columns
# correctly (see _symlog_targets' removal below).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util import transform_emulator_targets_forward  # noqa: E402

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 900   # wall-clock budget for autoresearch evaluation (15 minutes)
TOTAL_EPOCHS = 10000  # total epochs for the full training run (matches train.py default)

TRACER = os.environ.get("EMULATOR_TRACER", "LRG2")            # set to "" for no tracer prefix

# Opt-in log target normalization (default OFF -> identical to the base campaign).
# When EMULATOR_LOG_NORMALIZE=1, targets are symlog-transformed BEFORE the z-score,
# EXACTLY matching production train.py --log-normalize (sign * log1p(|y|/linthresh),
# per-column linthresh = min abs nonzero of the train split). Required for configs
# whose raw sigma spans many decades (e.g. base_omegak_w_wa), where raw-sigma MSE is
# outlier-dominated and not the objective production trains on.
LOG_NORMALIZE = os.environ.get("EMULATOR_LOG_NORMALIZE", "0") == "1"

_DEFAULT_DATA_DIR = os.path.expanduser("~/scratch/bedcosmo/num_tracers/emulator/bao/training_data/base_omegak_w_wa/covar/v3")
DATA_DIR = os.environ.get("EMULATOR_DATA_DIR", _DEFAULT_DATA_DIR)

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _drop_nonfinite_rows(x, y, split_name=""):
    """Drop rows with any NaN/Inf in x or y. Returns filtered arrays."""
    bad_x = (~np.isfinite(x)).any(axis=1)
    bad_y = (~np.isfinite(y)).any(axis=1)
    bad = bad_x | bad_y
    n_bad = bad.sum()
    if n_bad > 0:
        keep = ~bad
        x, y = x[keep], y[keep]
        print(f"Dropped {n_bad} {split_name} rows with non-finite values.")
    return x, y


def load_data():
    """Load train/test .npz files from DATA_DIR. Returns numpy arrays."""
    prefix = f"{TRACER}_" if TRACER else ""
    train = np.load(os.path.join(DATA_DIR, f"{prefix}train.npz"), allow_pickle=True)
    test = np.load(os.path.join(DATA_DIR, f"{prefix}test.npz"), allow_pickle=True)

    x_train = train["x"].astype(np.float32)
    y_train = train["y"].astype(np.float32)
    x_test = test["x"].astype(np.float32)
    y_test = test["y"].astype(np.float32)

    x_train, y_train = _drop_nonfinite_rows(x_train, y_train, "train")
    x_test, y_test = _drop_nonfinite_rows(x_test, y_test, "test")

    if len(x_train) == 0 or len(x_test) == 0:
        raise ValueError("After dropping non-finite rows, train or test set is empty.")

    # Needed to dispatch the transform per target family; every emulator .npz
    # carries it, and without it a rho_ column is indistinguishable from sigma_.
    target_names = [str(t) for t in train["target_names"]]

    return x_train, y_train, x_test, y_test, target_names


def _transform_targets(y_train, y_test, target_names, log_normalize):
    """Production's target transform, applied exactly as train.py applies it.

    Delegates to `util.transform_emulator_targets_forward`, which treats the two
    target families DIFFERENTLY:

      * `sigma_*` -> symlog, and only when `log_normalize` is set;
      * `rho_*`   -> arctanh, ALWAYS, in both arms (a correlation coefficient
                     crosses zero, so a symlog scaled by min|nonzero| is
                     meaningless for it).

    The sandbox used to symlog every column in the log arm and leave every
    column alone in the raw arm. Neither matches production for a `rho_` column.
    That was invisible while the only datasets here were `config/v2`-era, which
    carry `sigma_DV` as their third target; it became live when `config/v3`
    (2026-06-18) switched the anisotropic tracers to `rho_DH_DM`, and it means
    `validate.py`'s MSE was not production's objective for ANY config with a rho
    column -- including every fourier set. The linthresh derived on the TRAIN
    split is reused for test, as production does, so the two splits share a scale.
    """
    y_train_t, linthresh = transform_emulator_targets_forward(
        y_train, target_names, log_normalize=log_normalize)
    y_test_t, _ = transform_emulator_targets_forward(
        y_test, target_names, log_normalize=log_normalize, y_linthresh=linthresh)
    return y_train_t.astype(np.float32), y_test_t.astype(np.float32)


def standardize(x_train, y_train, x_test, y_test):
    """Z-score normalization with min-sigma guard. Stats computed from training set only."""
    x_mu = x_train.mean(axis=0, keepdims=True)
    x_sigma = np.maximum(
        x_train.std(axis=0, keepdims=True),
        1e-6 * (x_train.max(axis=0, keepdims=True) - x_train.min(axis=0, keepdims=True)),
    ) + 1e-8

    y_mu = y_train.mean(axis=0, keepdims=True)
    y_sigma = np.maximum(
        y_train.std(axis=0, keepdims=True),
        1e-6 * (y_train.max(axis=0, keepdims=True) - y_train.min(axis=0, keepdims=True)),
    ) + 1e-8

    x_train_n = (x_train - x_mu) / x_sigma
    x_test_n = (x_test - x_mu) / x_sigma
    y_train_n = (y_train - y_mu) / y_sigma
    y_test_n = (y_test - y_mu) / y_sigma

    for name, arr in [("x_train", x_train_n), ("y_train", y_train_n),
                      ("x_test", x_test_n), ("y_test", y_test_n)]:
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"Standardization produced non-finite values in {name}. "
                "Check for NaN/Inf in data or extreme outliers."
            )

    return x_train_n, y_train_n, x_test_n, y_test_n


# ---------------------------------------------------------------------------
# Module-level loading: data is loaded and moved to GPU on import
# ---------------------------------------------------------------------------

_xt, _yt, _xv, _yv, TARGET_NAMES = load_data()
# Applied in BOTH arms, not just the log one: rho_ columns take arctanh
# unconditionally in production, so skipping this for LOG_NORMALIZE=0 would
# leave the raw arm mismatched too.
_yt, _yv = _transform_targets(_yt, _yv, TARGET_NAMES, LOG_NORMALIZE)
_rho = [t for t in TARGET_NAMES if t.startswith("rho_")]
print(f"Target transform: sigma_ {'symlog' if LOG_NORMALIZE else 'raw'}"
      + (f", {'/'.join(_rho)} arctanh (always)" if _rho else "")
      + "  -- matches train.py")
_x_train_n, _y_train_n, _x_test_n, _y_test_n = standardize(_xt, _yt, _xv, _yv)

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x_train = torch.from_numpy(_x_train_n).to(_device)
y_train = torch.from_numpy(_y_train_n).to(_device)
x_test = torch.from_numpy(_x_test_n).to(_device)
y_test = torch.from_numpy(_y_test_n).to(_device)

IN_DIM = x_train.shape[1]
OUT_DIM = y_train.shape[1]

N_TRAIN = x_train.shape[0]

print(f"Data loaded: x_train={x_train.shape}, y_train={y_train.shape}, "
      f"x_test={x_test.shape}, y_test={y_test.shape}, device={_device}")

# ---------------------------------------------------------------------------
# Utilities (imported by train.py)
# ---------------------------------------------------------------------------

def make_dataloader(x, y, batch_size, shuffle=True):
    """Thin wrapper around TensorDataset + DataLoader."""
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def evaluate_test_mse(model):
    """
    Ground-truth metric: MSE on standardized test set.
    Returns float. Lower is better.
    DO NOT MODIFY — this is the fixed evaluation metric.
    """
    model.eval()
    preds = model(x_test)
    mse = torch.nn.functional.mse_loss(preds, y_test).item()
    return mse


# ---------------------------------------------------------------------------
# Main: verify data exists and print stats
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"\nData directory: {DATA_DIR}, Tracer: {TRACER or '(none)'}")
    print(f"Train: {x_train.shape[0]} samples, {x_train.shape[1]} inputs -> {y_train.shape[1]} outputs")
    print(f"Test:  {x_test.shape[0]} samples, {x_test.shape[1]} inputs -> {y_test.shape[1]} outputs")
    print(f"Device: {_device}")
    print(f"\nx_train stats: mean={x_train.mean().item():.4f}, std={x_train.std().item():.4f}")
    print(f"y_train stats: mean={y_train.mean().item():.4f}, std={y_train.std().item():.4f}")
    print(f"x_test  stats: mean={x_test.mean().item():.4f}, std={x_test.std().item():.4f}")
    print(f"y_test  stats: mean={y_test.mean().item():.4f}, std={y_test.std().item():.4f}")
    print("\nDone! Data ready for training.")
