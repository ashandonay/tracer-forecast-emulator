"""Data-driven axis scales: log, symlog or linear, chosen from dynamic range.

Every figure in this repo plots quantities whose ranges differ by orders of
magnitude between panels of the SAME figure -- a sigma target spanning five
decades next to a rho bounded in [-1, 1]. A per-figure scale choice is wrong for
one of them, and a per-panel choice made by hand goes stale the moment the data
changes. So the scale is decided from the data.

The rule is dynamic RANGE, not sign: log/symlog only when the values genuinely
span `min_decades` orders of magnitude, measured from the 2.5-97.5 percentile of
|value| so one sample near zero cannot collapse the linthresh and force a
spurious log axis on bounded data.

Lives here rather than in a caller because both `eval.py` (emulator error
figures) and `plotting/visualize_training_data.py` (training-set diagnostics)
need the same decision, and a figure that disagrees with another about whether
an axis is log is unreadable next to it.
"""
import numpy as np


def pick_scale(vals: np.ndarray, min_decades: float = 2.0) -> str:
    """Choose 'log', 'symlog', or 'linear' from the data's dynamic range, not its sign.

    A log/symlog axis is used only when the values genuinely span at least
    ``min_decades`` orders of magnitude, measured robustly from the 2.5-97.5 percentile
    range of |value|. This prevents a single sample near zero from collapsing the symlog
    linthresh and forcing a spurious log axis, so bounded O(1)-range parameters (e.g. the
    Ok/w0/wa uniform priors) render linear while genuine multi-decade quantities (the
    sigma targets) stay log.
    """
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return "linear"
    abs_nonzero = np.abs(v[v != 0])
    if abs_nonzero.size == 0:
        return "linear"
    lo, hi = np.percentile(abs_nonzero, [2.5, 97.5])
    if lo <= 0 or hi / lo < 10.0 ** min_decades:
        return "linear"
    return "log" if np.all(v > 0) else "symlog"


def robust_linthresh(vals: np.ndarray) -> float:
    """Symlog linthresh from the 10th percentile of |nonzero value| (not the min, which a
    single near-zero sample would collapse into ~5 fake decades of axis)."""
    abs_nonzero = np.abs(vals[np.isfinite(vals) & (vals != 0)])
    if abs_nonzero.size == 0:
        return 1e-6
    return max(float(np.percentile(abs_nonzero, 10)), 1e-12)


def log_bins(vals: np.ndarray, n_bins: int = 30, min_decades: float = 2.0) -> np.ndarray:
    """Return histogram bin edges matching the axis scale chosen by pick_scale."""
    scale = pick_scale(vals, min_decades)
    if scale == "log":
        return np.geomspace(vals.min(), vals.max(), n_bins + 1)
    if scale == "symlog":
        linthresh = robust_linthresh(vals)
        def fwd(x):
            return np.sign(x) * np.log10(1 + np.abs(x) / linthresh)
        def inv(y):
            return np.sign(y) * linthresh * (10 ** np.abs(y) - 1)
        t_min, t_max = fwd(vals.min()), fwd(vals.max())
        return inv(np.linspace(t_min, t_max, n_bins + 1))
    return np.linspace(vals.min(), vals.max(), n_bins + 1)


def set_log_or_symlog(ax, axis: str, vals: np.ndarray, min_decades: float = 2.0) -> None:
    """Set an axis scale from the data's dynamic range (see pick_scale). Bounded,
    low-dynamic-range data (e.g. Ok/w0/wa) stays linear."""
    setter = ax.set_xscale if axis == "x" else ax.set_yscale
    scale = pick_scale(vals, min_decades)
    if scale == "log":
        setter("log")
    elif scale == "symlog":
        setter("symlog", linthresh=robust_linthresh(vals))
    # linear: leave the matplotlib default
