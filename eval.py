import argparse
import math
from datetime import datetime

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import torch
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__))))
try:
    # Package context (deployed as bedcosmo.num_tracers.emulator).
    from .util import (
        latin_hypercube_samples,
        get_default_save_path,
        get_pipeline,
        TRACER_TYPE_CHOICES,
        build_model,
        decode_emulator_outputs,
        emulator_severity,
        emulator_per_target_error,
        mlflow_tracking_uri as util_mlflow_tracking_uri,
    )
except ImportError:
    # Script context (run directly from this dir; sys.path.insert above puts it first).
    from util import (
        latin_hypercube_samples,
        get_default_save_path,
        get_pipeline,
        TRACER_TYPE_CHOICES,
        build_model,
        decode_emulator_outputs,
        emulator_severity,
        emulator_per_target_error,
        mlflow_tracking_uri as util_mlflow_tracking_uri,
    )

def _pick_scale(vals: np.ndarray, min_decades: float = 2.0) -> str:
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


def _robust_linthresh(vals: np.ndarray) -> float:
    """Symlog linthresh from the 10th percentile of |nonzero value| (not the min, which a
    single near-zero sample would collapse into ~5 fake decades of axis)."""
    abs_nonzero = np.abs(vals[np.isfinite(vals) & (vals != 0)])
    if abs_nonzero.size == 0:
        return 1e-6
    return max(float(np.percentile(abs_nonzero, 10)), 1e-12)


def _log_bins(vals: np.ndarray, n_bins: int = 30, min_decades: float = 2.0) -> np.ndarray:
    """Return histogram bin edges matching the axis scale chosen by _pick_scale."""
    scale = _pick_scale(vals, min_decades)
    if scale == "log":
        return np.geomspace(vals.min(), vals.max(), n_bins + 1)
    if scale == "symlog":
        linthresh = _robust_linthresh(vals)
        def fwd(x):
            return np.sign(x) * np.log10(1 + np.abs(x) / linthresh)
        def inv(y):
            return np.sign(y) * linthresh * (10 ** np.abs(y) - 1)
        t_min, t_max = fwd(vals.min()), fwd(vals.max())
        return inv(np.linspace(t_min, t_max, n_bins + 1))
    return np.linspace(vals.min(), vals.max(), n_bins + 1)


def _set_plain_formatter(ax) -> None:
    """Ensure tick labels use compact text, not LaTeX scientific notation."""
    for axis in (ax.xaxis, ax.yaxis):
        scale = axis.get_scale()
        if scale == "linear":
            axis.set_major_locator(mticker.MaxNLocator(nbins=5, min_n_ticks=3))
        elif scale == "log":
            vmin, vmax = axis.get_view_interval()
            if vmin > 0 and vmax > 0 and vmax / vmin < 30:
                axis.set_major_locator(mticker.LogLocator(subs=[1, 2, 5], numticks=8))
        # Use plain '1e-3' style, not '$1 \times 10^{-3}$'
        axis.set_major_formatter(mticker.FuncFormatter(
            lambda v, _: "" if v == 0 else f"{v:.3g}"
        ))
        axis.set_minor_formatter(mticker.NullFormatter())
        axis.get_offset_text().set_visible(False)


def _set_log_or_symlog(ax, axis: str, vals: np.ndarray, min_decades: float = 2.0) -> None:
    """Set an axis scale from the data's dynamic range (see _pick_scale). Bounded,
    low-dynamic-range data (e.g. Ok/w0/wa) stays linear even under --log-scale."""
    setter = ax.set_xscale if axis == "x" else ax.set_yscale
    scale = _pick_scale(vals, min_decades)
    if scale == "log":
        setter("log")
    elif scale == "symlog":
        setter("symlog", linthresh=_robust_linthresh(vals))
    # linear: leave the matplotlib default


def _tol_normalized_error(y_pred, y_true, target_names, rtol, atol):
    """Per-sample coloring inputs for the eval corner plots.

    Returns
      severity        (N,) worst-target, scale-agnostic error: relative
                      |Δ|/|true| for sigma_* targets, absolute |Δ| for the rest
                      (rho_*, where a relative error is ill-defined near 0). This
                      is the continuous, threshold-free quantity the primary
                      ("relerr") plot shades by; it does NOT depend on atol/rtol.
      is_outlier      (N,) bool: sample fails np.isclose on ANY target — the
                      legacy pass/fail split, kept for the fallback colorings.
      regime_is_rtol  (N,) bool: for a failing sample, True if the target driving
                      the failure is rtol-dominated (|true| > atol/rtol), False if
                      atol-dominated. Only meaningful where is_outlier is True.
                      The crossover σ = atol/rtol is where the isclose budget
                      switches from an absolute floor (small σ, generous in
                      relative terms) to a pure rtol test (large σ, strict).
    """
    # Severity comes from util so eval, train and the autoresearch sandbox all
    # score physical error the same way (see util.emulator_per_target_error).
    severity = emulator_severity(y_pred, y_true, list(target_names))

    diff = np.abs(y_pred - y_true)
    is_close = np.isclose(y_pred, y_true, rtol=rtol, atol=atol)
    is_outlier = ~np.all(is_close, axis=1)

    crossover = atol / rtol if rtol > 0 else np.inf
    excess = diff - (atol + rtol * np.abs(y_true))  # >0 on a target that fails
    drive = np.argmax(excess, axis=1)               # target driving the failure
    regime_is_rtol = np.abs(y_true[np.arange(len(y_true)), drive]) > crossover
    return severity, is_outlier, regime_is_rtol


def _corner_plot(save_file, data, names, *, severity, is_outlier, regime_is_rtol,
                 mode, log_scale, min_decades, title, panel_size):
    """Triangle plot over ``data`` columns, colored per ``mode``:

      "relerr"  (default) — off-diagonals shade every point by continuous
                worst-target relative error (viridis, log color scale), with a
                full-height colorbar; the diagonal is the conventional marginal.
                No pass/fail threshold, so no atol/rtol artifact.
      "regime"  (fallback) — pass (blue) vs fail, with fails split into
                atol-dominated (orange, σ<atol/rtol) and rtol-dominated
                (red, σ>atol/rtol) so strictness fails are visually separable.
      "passfail" (legacy) — single-color pass/fail, the original behavior.
    """
    from matplotlib.colors import LogNorm
    n = len(names)
    fig, axes = plt.subplots(n, n, figsize=(panel_size * n, panel_size * n), squeeze=False)

    sev_lo, sev_hi = 1e-4, 1.0          # 0.01% .. 100% rel error, then saturate
    norm = LogNorm(vmin=sev_lo, vmax=sev_hi)
    sev_c = np.clip(severity, sev_lo, sev_hi)
    ok = ~is_outlier
    fail_atol = is_outlier & ~regime_is_rtol
    fail_rtol = is_outlier & regime_is_rtol
    # named by the error symptom, not the isclose regime (they invert): a small-sigma
    # fail (atol term dominates the budget) is one whose *relative* error |Δ|/σ blew up,
    # while a large-sigma fail (rtol term dominates) is a large *absolute* miss.
    lab_a = "relative-error fail (small σ, σ<atol/rtol)"
    lab_r = "absolute-error fail (large σ, σ>atol/rtol)"
    mappable = None

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                vals = data[:, i]
                bins = _log_bins(vals, min_decades=min_decades) if log_scale else np.linspace(vals.min(), vals.max(), 31)
                if mode == "relerr":
                    # conventional marginal; the error signal lives in the off-diagonal color
                    ax.hist(vals, bins=bins, color="tab:blue", alpha=0.6)
                else:
                    ax.hist(vals[ok], bins=bins, color="tab:blue", alpha=0.6, label="pass")
                    if mode == "regime":
                        ax.hist(vals[fail_atol], bins=bins, color="tab:orange", alpha=0.6, label=lab_a)
                        ax.hist(vals[fail_rtol], bins=bins, color="tab:red", alpha=0.6, label=lab_r)
                    else:
                        ax.hist(vals[is_outlier], bins=bins, color="tab:red", alpha=0.6, label="fail")
                if log_scale:
                    _set_log_or_symlog(ax, "x", vals, min_decades=min_decades)
            else:
                xv, yv = data[:, j], data[:, i]
                if mode == "relerr":
                    order = np.argsort(severity)  # draw worst points on top
                    mappable = ax.scatter(xv[order], yv[order], c=sev_c[order], s=5,
                                          cmap="viridis", norm=norm, alpha=0.7, linewidths=0)
                elif mode == "regime":
                    ax.scatter(xv[ok], yv[ok], s=4, alpha=0.35, color="tab:blue", label="pass")
                    ax.scatter(xv[fail_atol], yv[fail_atol], s=6, alpha=0.7, color="tab:orange", label=lab_a)
                    ax.scatter(xv[fail_rtol], yv[fail_rtol], s=6, alpha=0.7, color="tab:red", label=lab_r)
                else:
                    ax.scatter(xv[ok], yv[ok], s=4, alpha=0.4, color="tab:blue", label="pass")
                    ax.scatter(xv[is_outlier], yv[is_outlier], s=4, alpha=0.6, color="tab:red", label="fail")
                if log_scale:
                    _set_log_or_symlog(ax, "x", xv, min_decades=min_decades)
                    _set_log_or_symlog(ax, "y", yv, min_decades=min_decades)
            _set_plain_formatter(ax)
            ax.tick_params(axis="both", labelsize=8)
            if i == n - 1:
                ax.set_xlabel(names[j])
                ax.tick_params(axis="x", rotation=45)
            else:
                ax.tick_params(labelbottom=False)
            if j == 0:
                ax.set_ylabel(names[i])
            else:
                ax.tick_params(labelleft=False)

    if mode != "relerr":
        handles, labels = axes[n - 1, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper right", fontsize=11)
    fig.suptitle(title, fontsize=22, y=1.01)
    fig.tight_layout()
    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if not ax.get_visible():
                continue
            _set_plain_formatter(ax)
            if i != n - 1:
                ax.tick_params(labelbottom=False)
            if j != 0:
                ax.tick_params(labelleft=False)
    if mode == "relerr" and mappable is not None:
        # full-height colorbar to the right of the grid (added after tight_layout so
        # the panel positions are final); spans row 0 top to row n-1 bottom. Width is a
        # fixed fraction of a single panel so it stays proportionate as n grows, rather
        # than a fixed figure fraction (which reads as a thin sliver on a wide grid).
        top = axes[0, 0].get_position().y1
        bottom = axes[n - 1, 0].get_position().y0
        right = max(axes[i, i].get_position().x1 for i in range(n))
        panel_w = axes[n - 1, n - 1].get_position().width
        cax = fig.add_axes([right + 0.4 * panel_w, bottom, 0.28 * panel_w, top - bottom])
        cb = fig.colorbar(mappable, cax=cax)
        cb.set_label("worst-target rel. error  (σ: |Δ|/|true|)", fontsize=16)
        cb.ax.tick_params(labelsize=13)
    fig.savefig(save_file, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved triangle plot to: {save_file}")



def _load_test_split(ckpt, analysis, quantity, tracer_bin, data_dir=None):
    """Held-out test split for the dataset this checkpoint was trained on.

    The split is drawn (sklearn train_test_split) from the SAME LHS pool the
    training rows came from, labelled by the same generator, and never seen in
    training -- so for measuring emulator accuracy it is statistically equivalent
    to freshly generated eval samples, only larger (2000 rows vs a typical 1000
    live draws) and free. What it CANNOT do is detect drift between the generator
    that produced it and the generator as it stands today; that is what
    ``_generator_drift_check`` is for.

    Resolution order: explicit ``data_dir``, then the absolute path recorded in
    the checkpoint by train.py, then a rebuild from the checkpoint's
    data_release/cosmo_model/quantity plus its recorded version.
    """
    path = None
    if data_dir and os.path.isabs(data_dir) and os.path.isdir(data_dir):
        path = data_dir
    elif ckpt.get("data_path") and os.path.isdir(ckpt["data_path"]):
        path = ckpt["data_path"]
    else:
        root = get_default_save_path(
            analysis=analysis, quantity=quantity,
            cosmo_model=ckpt.get("cosmo_model"), data_release=ckpt.get("data_release"))
        version = data_dir or ckpt.get("data_dir")
        if version and os.path.isdir(os.path.join(root, version)):
            path = os.path.join(root, version)
    if path is None:
        raise FileNotFoundError(
            "Could not locate the test split for this checkpoint. Checkpoints written "
            "before train.py recorded 'data_path' do not carry it -- pass --data-dir "
            "with the absolute dataset directory (or 'vN'), or use --source live."
        )
    prefix = f"{tracer_bin}_" if tracer_bin else ""
    f = os.path.join(path, f"{prefix}test.npz")
    if not os.path.exists(f):
        raise FileNotFoundError(f"No test split at {f}")
    a = np.load(f, allow_pickle=True)
    print(f"Scoring against held-out test split: {f}  (n={len(a['x'])})")
    return (a["x"].astype(np.float32), a["y"].astype(np.float32),
            list(a["target_names"]), list(a["param_names"]), path)


def _generator_drift_check(x_raw, y_stored, target_names, setup, ground_truth_fn,
                           param_names, n, seed=0):
    """Re-label a few stored rows with the CURRENT generator and compare.

    This is the check the live-sampling path was implicitly providing, isolated:
    it compares stored labels against freshly computed labels AT THE SAME
    parameter values, so it measures generator drift alone rather than
    confounding it with emulator error. That distinction matters here -- the
    with_now='peakaverage' de-wiggling bug mislabelled sigma by ~2x, and an
    emulator scored against its own stale labels would have looked perfect.

    Returns None when disabled or when no row could be re-labelled.
    """
    if n <= 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x_raw), size=min(n, len(x_raw)), replace=False)
    stored, fresh = [], []
    failures = 0
    for i in idx:
        sample = {p: float(v) for p, v in zip(param_names, x_raw[i])}
        try:
            t = ground_truth_fn(setup, sample)
            vals = [t[k] for k in target_names]
            if not all(np.isfinite(vals)):
                failures += 1
                continue
        except Exception:
            failures += 1
            continue
        stored.append(y_stored[i]); fresh.append(vals)
    if not stored:
        print(f"Drift check: no row could be re-labelled ({failures} failures) -- SKIPPED")
        return None
    stored = np.asarray(stored, dtype=np.float64)
    fresh = np.asarray(fresh, dtype=np.float64)
    per = emulator_per_target_error(fresh, stored, target_names)
    out = {nm: float(np.median(per[:, j])) for j, nm in enumerate(target_names)}
    worst = max(out.values())
    print(f"Generator drift check on {len(stored)} re-labelled rows "
          f"({failures} failed): median |stored vs regenerated| per target: "
          + ", ".join(f"{k} {v:.3%}" for k, v in out.items()))
    if worst > 0.01:
        print(f"  *** WARNING: up to {worst:.2%} disagreement between the stored labels "
              f"and the current generator. The dataset may predate a pipeline change; "
              f"emulator accuracy below is measured against the STORED labels.")
    else:
        print(f"  generator agrees with the stored labels to {worst:.3%} -- no drift.")
    return out


def _run_descriptor(ckpt, analysis, quantity, tracer_bin, data_path=None):
    """Human-readable identity of what is being evaluated, for figure titles.

    Names the DATA and the configuration rather than the model_config key: the key
    (e.g. "dr1_base_config") is an index into model_config.yaml, not a description,
    and it stays the same while the dataset underneath it changes -- which is
    exactly the confusion that made the v4-vs-v5 distinction easy to miss.

    Fields come from the checkpoint where present. Checkpoints written before
    train.py recorded data_release/data_dir carry neither, so those are recovered
    from the resolved dataset path (.../training_data/{release}/{cosmo}/{space}/{vN}).
    Anything still unknown is omitted rather than guessed.
    """
    release = ckpt.get("data_release")
    version = ckpt.get("data_dir")
    if data_path and (release is None or version is None):
        parts = os.path.normpath(str(data_path)).split(os.sep)
        if "training_data" in parts:
            tail = parts[parts.index("training_data") + 1:]
            if version is None and len(tail) >= 4:
                version = tail[3]
            if release is None and len(tail) >= 1:
                release = tail[0]
    bits = [
        ("dataset", (release or "").upper() or None),
        ("analysis", (analysis or "").upper() or None),
        ("cosmo", ckpt.get("cosmo_model")),
        ("space", quantity),
        ("data", version),
        ("tracer", tracer_bin),
    ]
    return ", ".join(f"{k}: {v}" for k, v in bits if v)


def run_eval(model_path: str, save_path: str, analysis: str = "shapefit", quantity: str | None = None, n_samples: int = 500, seed: int = 42, source: str = "test-split", drift_samples: int = 40, data_dir: str | None = None, rtol: float = 5e-3, atol: float = 1e-4, log_scale: bool = False, tracer_bin: str | None = None, min_decades: float = 2.0, triangle_color: str = "relerr") -> None:
    os.makedirs(save_path, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    np.random.seed(seed)

    # Load trained model
    # Prefer GPU 1 when 2+ are visible (leaves GPU 0 free); fall back to cuda:0 under
    # a masked/single-GPU set (e.g. CUDA_VISIBLE_DEVICES=1). Override via EMULATOR_DEVICE.
    if torch.cuda.is_available():
        _default_dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda"
        device = torch.device(os.environ.get("EMULATOR_DEVICE", _default_dev))
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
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
    y_linthresh = ckpt["y_linthresh"].cpu().numpy() if ckpt.get("y_linthresh") is not None else None
    param_names = ckpt["param_names"]
    ckpt_target_names = ckpt["target_names"]

    # Resolve the ground-truth quantity. An explicit --quantity wins; otherwise use the
    # generator the model was trained against (recorded in the checkpoint), falling back
    # to the per-analysis default. This prevents silently scoring a config-space emulator
    # against the Fourier-space ('covar') ground truth (they differ ~10%).
    if quantity is None:
        quantity = ckpt.get("quantity") or ("config" if analysis == "bao" else "covar")
    print(f"Using ground-truth quantity: {quantity}"
          + (f"  (from checkpoint)" if ckpt.get("quantity") == quantity else "  (default/CLI)"))

    default_priors, target_names, ground_truth_fn, setup = get_pipeline(analysis, quantity, tracer_bin=tracer_bin, param_names=param_names)

    if source not in ("test-split", "live"):
        raise ValueError(f"source must be 'test-split' or 'live', got {source!r}")

    _split_path = None
    if source == "test-split":
        # Default: score the emulator on its own held-out split (free, 2x the rows
        # of a typical live run), and spend a few live evaluations on the question
        # the test split genuinely cannot answer -- whether the generator still
        # produces those labels.
        x_raw, y_true, split_targets, split_params, _split_path = _load_test_split(
            ckpt, analysis, quantity, tracer_bin, data_dir=data_dir)
        if list(split_targets) != list(target_names):
            raise ValueError(
                f"test split targets {split_targets} != pipeline targets "
                f"{list(target_names)}; the dataset and the --quantity disagree.")
        if list(split_params) != list(param_names):
            raise ValueError(
                f"test split params {split_params} != checkpoint params {list(param_names)}")
        _generator_drift_check(x_raw, y_true, list(target_names), setup,
                               ground_truth_fn, list(param_names), drift_samples,
                               seed=seed)
    else:
        true_rows = []
        param_rows = []
        skipped = 0
        batch_seed = seed
        # `skipped` used to swallow EVERY exception with no escape: when the ground
        # truth failed for all samples (e.g. the bao Fourier path raising
        # KeyError('Ok') because the fixed cosmo params were never passed), this
        # loop spun forever at 100% CPU, printing nothing. Hours of "the eval is
        # slow" were a call that never once succeeded. Track consecutive failures
        # and re-raise the real cause instead of retrying into the void.
        last_exc = None
        consecutive_failures = 0
        MAX_CONSECUTIVE_FAILURES = 50
        while len(true_rows) < n_samples:
            remaining = n_samples - len(true_rows)
            draws = latin_hypercube_samples(default_priors, n_samples=remaining, seed=batch_seed)
            batch_seed += 1
            for sample in draws:
                try:
                    targets = ground_truth_fn(setup, sample)
                    vals = [targets[t] for t in target_names]
                    if not all(np.isfinite(vals)):
                        skipped += 1
                        consecutive_failures += 1
                        continue
                    true_rows.append(vals)
                    param_rows.append([sample[p] for p in param_names])
                    consecutive_failures = 0
                except Exception as exc:
                    skipped += 1
                    consecutive_failures += 1
                    last_exc = exc
                    continue
                finally:
                    if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                        raise RuntimeError(
                            f"ground truth failed for {consecutive_failures} consecutive "
                            f"samples (analysis={analysis!r}, quantity={quantity!r}, "
                            f"tracer_bin={tracer_bin!r}); accepted {len(true_rows)} of "
                            f"{n_samples}. Last error: {type(last_exc).__name__}: {last_exc}"
                        ) from last_exc
                if len(true_rows) >= n_samples:
                    break

        print(f"Collected {len(true_rows)} accepted samples ({skipped} rejected).")

        y_true = np.array(true_rows, dtype=np.float32)
        x_raw = np.array(param_rows, dtype=np.float32)

    # NN predictions (standardize -> predict -> unstandardize)
    x_norm = (x_raw - x_mu) / x_sigma
    with torch.no_grad():
        y_pred_norm = model(torch.from_numpy(x_norm).to(device)).cpu().numpy()
    y_pred = decode_emulator_outputs(
        y_pred_norm,
        y_mu,
        y_sigma,
        ckpt_target_names,
        log_normalize=log_normalize,
        y_linthresh=y_linthresh,
    )

    # Two companion figures: RELATIVE error and ABSOLUTE error, each stacked by
    # Om band. They disagree about where the model is weakest, and both are right:
    # for LRG2's sigma_DH the Spearman correlation with Om is +0.74 in absolute
    # terms but -0.16 in relative terms, because low Om gives a tiny sigma (large
    # relative, negligible absolute error) and high Om a huge one (the reverse).
    # Neither view alone locates a deficiency, so both are produced.
    #
    # Each figure uses ONE convention throughout, including rho -- an earlier
    # version mixed an absolute rho median with a relative rho bias and drew a
    # relative tolerance line on an absolute axis.
    #
    # No signed-bias number in the panel titles: these axes are unsigned, so a
    # signed statistic printed above them has nothing to correspond to and reads
    # as a contradiction. Bias belongs on a plot that shows sign.
    #
    # No isclose/rtol marker: that criterion is |pred-true| <= atol + rtol*|true|,
    # a sigma-dependent hybrid of both axes, so no vertical line on either plot
    # can represent it. Drawing one at rtol implied 59.7% of LRG2 samples were
    # "bad" where only 19.8% actually failed the test.
    #
    # log10 x-axis: |error| spans ~4 decades here, and on a linear axis 97% of
    # samples fall in the first of 45 bins. The apparent peak is the mode of
    # log|error| (the typical magnitude), not a preferred non-zero error.
    om_idx = list(param_names).index("Om") if "Om" in list(param_names) else None
    bands = [(0.0, 0.10), (0.10, 0.25), (0.25, 0.45), (0.45, 0.70), (0.70, 1.00)]
    band_colors = plt.cm.viridis(np.linspace(0, 0.95, len(bands)))
    who = _run_descriptor(ckpt, analysis, quantity, tracer_bin, _split_path)
    src = "held-out test split" if source == "test-split" else "live samples"
    abs_err = np.abs(y_pred - y_true)

    def _error_figure(kind):
        """kind: 'rel' (|dy|/|y|) or 'abs' (|dy|). One convention for all targets."""
        n_targets = len(target_names)
        ncols = min(n_targets, 4)
        nrows = math.ceil(n_targets / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows))
        axes = np.atleast_1d(axes).flatten()
        for i, name in enumerate(target_names):
            ax = axes[i]
            if kind == "rel":
                vals = abs_err[:, i] / np.maximum(np.abs(y_true[:, i]), 1e-12)
            else:
                vals = abs_err[:, i]
            pos = vals[np.isfinite(vals) & (vals > 0)]
            if pos.size == 0:
                ax.set_visible(False)
                continue
            lg = np.log10(np.clip(vals, np.percentile(pos, 0.5) * 1e-2, None))
            bins = np.linspace(np.percentile(lg, 0.5), np.percentile(lg, 99.5), 45)
            if om_idx is not None:
                stacks, labels, colors = [], [], []
                for (lo, hi), c in zip(bands, band_colors):
                    m = (x_raw[:, om_idx] >= lo) & (x_raw[:, om_idx] < hi)
                    if m.any():
                        stacks.append(lg[m]); labels.append(f"{lo:.2f}-{hi:.2f}"); colors.append(c)
                ax.hist(stacks, bins=bins, stacked=True, color=colors, label=labels,
                        edgecolor="black", linewidth=0.3)
                ax.legend(title=r"$\Omega_m$", fontsize=6, title_fontsize=6, loc="upper right")
            else:
                ax.hist(lg, bins=bins, edgecolor="black", linewidth=0.3, color=band_colors[2])
            med = float(np.median(vals))
            ax.axvline(np.log10(med), color="red", ls="--", lw=1.2, label="_nolegend_")
            if kind == "rel":
                head = f"median {med * 100:.2f}%"
                xlab = "log10 relative error"
            else:
                head = f"median {med:.3g}"
                xlab = "log10 absolute error  [target units]"
            ax.set_xlabel(xlab, fontsize=8)
            ax.set_ylabel("Count")
            ax.set_title(f"{name}   {head}", fontsize=9)
        for i in range(len(target_names), len(axes)):
            axes[i].set_visible(False)
        word = "RELATIVE" if kind == "rel" else "ABSOLUTE"
        fig.suptitle(f"{who} — {word} error stacked by $\\Omega_m$ band  "
                     f"({src}, n={len(y_true)})\nred = overall median", fontsize=11)
        fig.tight_layout()
        out = os.path.join(save_path, f"eval_{kind}_{timestamp}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {word.lower()}-error plot to: {out}")

    _error_figure("rel")
    _error_figure("abs")

    # --- Triangle plots, colored per triangle_color (see _corner_plot) ---
    # The pass/fail and severity inputs are threshold/coloring choices only; they are
    # computed once from the single sampled (y_pred, y_true) set and reused for every
    # requested mode, so no mode triggers a fresh ground-truth pass.
    severity, is_outlier, regime_is_rtol = _tol_normalized_error(
        y_pred, y_true, list(ckpt_target_names), rtol, atol)
    n_outlier = int(is_outlier.sum())
    panel_size = 4 if log_scale else 3
    modes = [triangle_color] if isinstance(triangle_color, str) else list(triangle_color)
    for mode in modes:
        if mode == "relerr":
            subtitle = f"median rel err {np.median(severity) * 100:.2f}%  (n={len(severity)})"
        else:
            subtitle = f"{n_outlier}/{len(is_outlier)} fail (rtol={rtol}, atol={atol})"

        _corner_plot(
            os.path.join(save_path, f"eval_triangle_params_{mode}_{timestamp}.png"),
            x_raw, list(param_names), severity=severity, is_outlier=is_outlier,
            regime_is_rtol=regime_is_rtol, mode=mode, log_scale=log_scale,
            min_decades=min_decades, title=f"Cosmo inputs — {subtitle}", panel_size=panel_size)

        _corner_plot(
            os.path.join(save_path, f"eval_triangle_targets_{mode}_{timestamp}.png"),
            y_true, list(ckpt_target_names), severity=severity, is_outlier=is_outlier,
            regime_is_rtol=regime_is_rtol, mode=mode, log_scale=log_scale,
            min_decades=min_decades, title=f"Target outputs — {subtitle}", panel_size=panel_size)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ShapeFit NN against the extractor.")
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="MLflow run ID. Resolves model.pt and save path from the run's artifacts.",
    )
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Directory from a training run (contains model.pt). Plots are saved here.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to model.pt (ignored if --run-id or --run-dir is set).",
    )
    parser.add_argument("--n-samples", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source", choices=["test-split", "live"], default="test-split",
                        help="Where the ground truth comes from. 'test-split' (default) scores "
                             "the model on its own held-out split: statistically equivalent to "
                             "fresh draws (same prior, same LHS sampler, same generator, unseen "
                             "in training), but larger and free. 'live' regenerates ground truth "
                             "from the current pipeline for --n-samples fresh draws -- minutes, "
                             "and what you want when validating the generator itself.")
    parser.add_argument("--drift-samples", type=int, default=40,
                        help="With --source test-split, re-label this many stored rows with the "
                             "CURRENT generator and report how far they moved. This is the one "
                             "thing a stored split cannot tell you; it catches a dataset that "
                             "predates a pipeline change. 0 disables. Default: 40.")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Dataset directory for --source test-split ('vN' or an absolute "
                             "path). Default: the path train.py recorded in the checkpoint.")
    parser.add_argument("--rtol", type=float, default=2e-3, help="Relative tolerance for allclose outlier check (default: 2e-3).")
    parser.add_argument("--atol", type=float, default=2e-3, help="Absolute tolerance for allclose outlier check (default: 2e-3).")
    parser.add_argument("--log-scale", action="store_true", help="Use log/symlog scale on the triangle plot axes and the error-histogram x-axis.")
    parser.add_argument("--min-decades", type=float, default=2.0,
                        help="With --log-scale, only use a log/symlog axis when the data spans at "
                             "least this many orders of magnitude (robust 2.5-97.5 pct of |value|); "
                             "otherwise linear. Prevents bounded params (Ok/w0/wa) from getting a "
                             "spurious symlog axis. Default: 2.0.")
    parser.add_argument(
        "--analysis",
        type=str,
        default="shapefit",
        help="Analysis type: 'shapefit' or 'bao'.",
    )
    parser.add_argument(
        "--quantity",
        type=str,
        default=None,
        help="Ground-truth quantity. If omitted, resolved from the checkpoint's recorded "
             "'quantity', else the per-analysis default (bao -> 'config', the emulator's "
             "training generator; shapefit -> 'covar'). For bao: 'config' (config-space "
             "XiSigmaGenerator, matches training) or 'covar' (Fourier-space Fisher). For "
             "shapefit: 'covar' or 'mean'. Pass explicitly only to override.",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Where to save plots (default: resolved from run-id/run-dir, else get_default_save_path()).",
    )
    parser.add_argument(
        "--tracer-bin",
        dest="tracer_bin",
        type=str,
        default=None,
        choices=TRACER_TYPE_CHOICES,
        help="DESI tracer bin (e.g. BGS, LRG1). Sets zrange, z_eff, and N_tracers bounds for evaluation.",
    )
    parser.add_argument(
        "--triangle-color",
        dest="triangle_color",
        type=str,
        default="relerr,regime",
        help="Triangle-plot coloring mode(s), comma-separated. Rendering each extra "
             "mode is near-free once the sample is drawn, so the default renders both "
             "'relerr' (continuous rel-error shading, threshold-free) and 'regime' "
             "(pass/fail with relative- vs absolute-error fails split). Also available: "
             "'passfail' (legacy single-color). Pass e.g. 'relerr' for just one.",
    )
    args = parser.parse_args()
    triangle_modes = [m.strip() for m in args.triangle_color.split(",") if m.strip()]
    _valid = {"relerr", "regime", "passfail"}
    _bad = set(triangle_modes) - _valid
    if _bad:
        parser.error(f"--triangle-color: unknown mode(s) {sorted(_bad)}; choose from {sorted(_valid)}")

    if args.run_id is not None:
        import mlflow
        mlflow.set_tracking_uri(util_mlflow_tracking_uri(args.analysis))
        run = mlflow.get_run(args.run_id)
        artifact_uri = run.info.artifact_uri
        if artifact_uri.startswith("file://"):
            artifact_uri = artifact_uri[7:]
        model_path = os.path.join(artifact_uri, "checkpoints", "model_best.pt")
        save_path = args.save_path or artifact_uri
    elif args.run_dir is not None:
        model_path = os.path.join(args.run_dir, "checkpoints", "model_best.pt")
        save_path = args.save_path or args.run_dir
    else:
        if args.model_path is None:
            raise ValueError("Either --run-id, --run-dir, or --model-path must be set.")
        model_path = args.model_path
        save_path = args.save_path or get_default_save_path(analysis=args.analysis, quantity=args.quantity)


    run_eval(
        model_path,
        save_path,
        analysis=args.analysis,
        quantity=args.quantity,
        n_samples=args.n_samples,
        source=args.source,
        drift_samples=args.drift_samples,
        data_dir=args.data_dir,
        seed=args.seed,
        rtol=args.rtol,
        atol=args.atol,
        log_scale=args.log_scale,
        tracer_bin=args.tracer_bin,
        min_decades=args.min_decades,
        triangle_color=triangle_modes,
    )


if __name__ == "__main__":
    main()
