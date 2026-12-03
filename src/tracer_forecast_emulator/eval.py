import argparse
import json
import math
from datetime import datetime

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D
import numpy as np
import torch
import os
from tracer_forecast_emulator.util import (
    latin_hypercube_samples,
    get_default_save_path,
    get_pipeline,
    check_checkpoint_coords,
    TRACER_TYPE_CHOICES,
    load_model,
    model_label,
    predict,
    forecast,
    FORECAST_QUANTITIES,
    unscale_targets,
    emulator_per_target_error,
    mlflow_tracking_uri as util_mlflow_tracking_uri,
    plots_dir,
)

# Axis-scale decisions live in plotting/ so this module and
# plotting/visualize_training_data.py cannot disagree about whether an axis is log.
from tracer_forecast_emulator.plotting.scales import log_bins, pick_scale, set_log_or_symlog  # noqa: E402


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


def _tol_normalized_error(y_pred, y_true, target_names, rtol, atol):
    """Per-sample coloring inputs for the eval corner plots.

    Returns
      severity     (N,) worst-target, scale-agnostic error: relative |Δ|/|true|
                   for sigma_* targets, absolute |Δ| for the rest (rho_*, where a
                   relative error is ill-defined near 0). This is the continuous,
                   threshold-free quantity the "relerr" plot shades by; it does
                   NOT depend on atol/rtol.
      target_fail  (N, T) bool: each target judged on that same scale -- a
                   sigma_* target fails when |Δ|/|true| > rtol, any other when
                   |Δ| > atol. The "passfail" plots color from this.
    """
    # Errors come from util so eval, train and the autoresearch sandbox all score
    # physical error the same way (see util.emulator_per_target_error).
    per_target = emulator_per_target_error(y_pred, y_true, list(target_names))
    thresh = np.array([rtol if _is_relative(n) else atol for n in target_names])
    return per_target.max(axis=1), per_target > thresh


def _is_relative(target_name):
    """Whether a target is judged by relative error (see emulator_per_target_error)."""
    return target_name.startswith("sigma_")


def _corner_plot(save_file, data, names, *, severity, target_fail, mode,
                 min_decades, title, panel_size, per_target=False):
    """Triangle plot over ``data`` columns, colored per ``mode``:

      "relerr"  (default) — off-diagonals shade every point by continuous
                worst-target relative error (viridis, log color scale), with a
                full-height colorbar; the diagonal is the conventional marginal.
                No pass/fail threshold, so no atol/rtol artifact.
      "passfail" — pass (blue) / fail (red), each target judged on its own
                scale (``target_fail``). With ``per_target`` (the targets
                triangle, whose columns ARE the targets) a point fails in a panel
                only if one of that panel's own targets fails -- a row failing on
                one rho does not paint the sigma panels. Otherwise (the inputs
                triangle, which has no per-target panels) a row fails if any
                target does.
    """
    from matplotlib.colors import LogNorm
    n = len(names)
    fig, axes = plt.subplots(n, n, figsize=(panel_size * n, panel_size * n), squeeze=False)

    sev_lo, sev_hi = 1e-4, 1.0          # 0.01% .. 100% rel error, then saturate
    norm = LogNorm(vmin=sev_lo, vmax=sev_hi)
    sev_c = np.clip(severity, sev_lo, sev_hi)
    if per_target and mode == "passfail":
        assert target_fail.shape[1] == n, "per_target needs one fail column per plotted column"
    row_fail = target_fail.any(axis=1)

    def _fails(i, j):
        return target_fail[:, i] | target_fail[:, j] if per_target else row_fail

    mappable = None

    for i in range(n):
        for j in range(n):
            ax = axes[i, j]
            if j > i:
                ax.set_visible(False)
                continue
            if i == j:
                vals = data[:, i]
                # Scale is decided PER AXIS from the data span, not from a global
                # flag: the sigma targets span ~5 decades (a couple of extreme
                # points otherwise squash everything into the first bin) while
                # rho is bounded and must stay linear. pick_scale self-gates on
                # min_decades, so bounded quantities are unaffected.
                _auto = pick_scale(vals, min_decades=min_decades) != "linear"
                bins = log_bins(vals, min_decades=min_decades) if _auto else np.linspace(vals.min(), vals.max(), 31)
                if mode == "relerr":
                    # conventional marginal; the error signal lives in the off-diagonal color
                    ax.hist(vals, bins=bins, color="tab:blue", alpha=0.6)
                else:
                    f = _fails(i, i)
                    ax.hist([vals[~f], vals[f]], bins=bins, color=["tab:blue", "tab:red"],
                            alpha=0.6, stacked=True)
                    if per_target:
                        ax.set_title(f"{int(f.sum())} fail", fontsize=9)
                set_log_or_symlog(ax, "x", vals, min_decades=min_decades)
            else:
                xv, yv = data[:, j], data[:, i]
                if mode == "relerr":
                    order = np.argsort(severity)  # draw worst points on top
                    mappable = ax.scatter(xv[order], yv[order], c=sev_c[order], s=5,
                                          cmap="viridis", norm=norm, alpha=0.7, linewidths=0)
                else:
                    f = _fails(i, j)
                    ax.scatter(xv[~f], yv[~f], s=4, alpha=0.35, color="tab:blue", label="pass")
                    ax.scatter(xv[f], yv[f], s=6, alpha=0.7, color="tab:red",
                               label="fail (this panel's targets)" if per_target else "fail (any target)")
                set_log_or_symlog(ax, "x", xv, min_decades=min_decades)
                set_log_or_symlog(ax, "y", yv, min_decades=min_decades)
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
            # Park it in the empty upper-right of the corner grid. A figure-level
            # "upper right" legend sat on top of the suptitle, which the two-line
            # descriptive title made unreadable.
            if n >= 2:
                host = axes[0, n - 1]
                host.set_visible(True)
                host.axis("off")
                host.legend(handles, labels, loc="center", fontsize=10, frameon=True)
            else:
                fig.legend(handles, labels, loc="upper right", fontsize=10,
                           bbox_to_anchor=(1.0, 0.90))
    fig.suptitle(title, fontsize=15, y=1.02, va="bottom")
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
    Anything still unknown is omitted rather than guessed. Field names are set in
    bold.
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
    return ", ".join(f"{_bold(k)}: {v}" for k, v in bits if v)


def _bold(label):
    """A figure-title label in bold (mathtext), so the field names stand out."""
    return f"$\\bf{{{label}}}$"


def run_eval(model_path: str, save_path: str, analysis: str = "shapefit", quantity: str | None = None, n_samples: int = 500, seed: int = 42, source: str = "test-split", drift_samples: int = 40, data_dir: str | None = None, rtol: float = 5e-3, atol: float = 1e-4, tracer_bin: str | None = None, min_decades: float = 2.0, triangle_color: str = "relerr") -> None:
    os.makedirs(save_path, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    np.random.seed(seed)

    # Load trained model
    # CPU by default: eval is one forward pass over a few thousand rows, and the
    # GPUs on shared boxes may be running other people's jobs. Set
    # EMULATOR_DEVICE (e.g. cuda:0) to use one.
    device = torch.device(os.environ.get("EMULATOR_DEVICE", "cpu"))
    print(f"Using device: {device}")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    # Built now, not inside predict(), so a checkpoint that cannot load fails
    # before the live ground truth spends minutes on it.
    model = load_model(ckpt).to(device)

    param_names = ckpt["param_names"]
    ckpt_target_names = ckpt["target_names"]
    # If scale_data.py rewrote the training targets, the net predicts the SCALED
    # quantity while the forecast pipeline returns physical units. Divide the
    # factor back out of both the predictions and the stored test split, or every
    # number below is off by hrdrag (a factor of 10-1000 on this box's prior).
    scale_expressions = ckpt.get("scale_expressions") or []
    if scale_expressions:
        print(f"Checkpoint trained on scaled targets: y *= {' * '.join(scale_expressions)}"
              f"  (inverted here; all results are physical)")

    # Resolve the ground-truth quantity. An explicit --quantity wins; otherwise use the
    # generator the model was trained against (recorded in the checkpoint), falling back
    # to the per-analysis default. This prevents silently scoring a config-space emulator
    # against the Fourier-space ('covar') ground truth (they differ ~10%).
    if quantity is None:
        quantity = ckpt.get("quantity") or ("config" if analysis == "bao" else "covar")
    # Whenever the quantity is the one the checkpoint records -- resolved or passed
    # explicitly -- its coordinates must agree: a coordinate quantity's plain name once
    # meant theta's coordinates. An explicit different quantity is a deliberate
    # cross-score and is left alone.
    if ckpt.get("quantity") in (None, quantity):
        check_checkpoint_coords(ckpt, quantity, analysis)
    print(f"Using ground-truth quantity: {quantity}"
          + (f"  (from checkpoint)" if ckpt.get("quantity") == quantity else "  (default/CLI)"))

    default_priors, target_names, ground_truth_fn, setup = get_pipeline(analysis, quantity, tracer_bin=tracer_bin, param_names=param_names)
    if quantity in FORECAST_QUANTITIES.get(analysis, ()):
        # Score against `forecast`, which runs the label generator's own worker
        # on its own task, rather than get_pipeline's separate construction of
        # the same configuration: one specification of the labels, not two.
        # get_pipeline still supplies the priors; its own ground truth remains
        # for the quantities forecast does not compute (bao covar, shapefit mean).
        def ground_truth_fn(_setup, sample, _q=quantity, _tracer=tracer_bin):
            cosmo = {k: v for k, v in sample.items() if k != "N_tracers"}
            return forecast(analysis, _tracer, sample["N_tracers"], quantity=_q, **cosmo)
    # Live draws cover the box this checkpoint was trained on, not the current
    # design box (util.ntracers_range), which can differ from an older dataset's.
    if "N_tracers" in default_priors and ckpt.get("x_train_min") is not None:
        i_n = list(param_names).index("N_tracers")
        log_n = "N_tracers" in (ckpt.get("log_inputs") or [])
        default_priors["N_tracers"] = {
            "dist": "loguniform" if log_n else "uniform",
            "low": float(ckpt["x_train_min"].reshape(-1)[i_n]),
            "high": float(ckpt["x_train_max"].reshape(-1)[i_n])}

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
        # The split on disk is scaled the same way the training rows were; the
        # generator it is about to be compared against is not. Unscale first, or
        # the drift check reports the scale factor as generator drift.
        y_true = unscale_targets(y_true, scale_expressions, x_raw,
                                 param_names, target_names).astype(np.float32)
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

    # NN predictions in physical units (util.predict: log_inputs, standardize,
    # forward, decode, invert scale_expressions).
    pred = predict(ckpt, x_raw, device=device, model=model)
    y_pred = np.stack([pred[t] for t in ckpt_target_names], axis=-1)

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
    severity, target_fail = _tol_normalized_error(
        y_pred, y_true, list(ckpt_target_names), rtol, atol)
    rel_cols = np.array([_is_relative(t) for t in ckpt_target_names])
    criteria = []
    if rel_cols.any():
        criteria.append(f"σ fails if |Δ|/σ > {rtol:g}")
    if (~rel_cols).any():
        criteria.append(f"ρ fails if |Δ| > {atol:g}")
    # Log axes need a little more room for tick labels; scale is now decided
    # per axis, so size for the roomier case.
    panel_size = 3.5
    modes = [triangle_color] if isinstance(triangle_color, str) else list(triangle_color)
    for mode in modes:
        if mode == "relerr":
            subtitle = f"median rel err {np.median(severity) * 100:.2f}%  (n={len(severity)})"
        else:
            n_any = int(target_fail.any(axis=1).sum())
            subtitle = f"{n_any}/{len(target_fail)} rows fail a target  ({'; '.join(criteria)})"

        common = dict(severity=severity, target_fail=target_fail, mode=mode,
                      min_decades=min_decades, panel_size=panel_size)
        _corner_plot(
            os.path.join(save_path, f"eval_triangle_params_{mode}_{timestamp}.png"),
            x_raw, list(param_names), title=f"{who}\nCosmo inputs — {subtitle}", **common)

        _corner_plot(
            os.path.join(save_path, f"eval_triangle_targets_{mode}_{timestamp}.png"),
            y_true, list(ckpt_target_names), per_target=True,
            title=f"{who}\nTarget outputs — {subtitle}", **common)

    model_desc = model_label(ckpt.get("architecture", "model"), ckpt.get("model_kwargs") or {})
    if ckpt.get("epoch") is not None:
        model_desc += f", epoch {ckpt['epoch']}"
    _per_input_figures(save_path, timestamp, x_raw, list(param_names), y_true, y_pred,
                       list(ckpt_target_names), who, f"{src}, n={len(y_true)}", model_desc)
    if _split_path is not None:
        from_samples = _sample_source(_split_path, tracer_bin, x_raw)
        if from_samples is None:
            print("No per-row sample source in the test split; skipping the sampling figure.")
        else:
            _sampling_figure(save_path, timestamp, x_raw, list(param_names), y_true,
                             list(ckpt_target_names), from_samples, who,
                             f"{src}, n={len(y_true)}")


def _sample_source(split_path, tracer_bin, x_raw):
    """Per test row, whether its cosmology came from the cosmology-sample file
    (True) or the uniform draw over the prior box (False); None when not recorded.

    Generation records this as ``from_cosmo_samples``. A dataset scaled by
    ``scale_data.py`` carries it too; for one that does not, it is read from the
    unscaled source the scaled copy was made from (``scale_info.json``'s
    ``source_dir``, or the directory of that name beside this one), whose rows
    are the same rows in the same order. The inputs must match exactly.
    """
    name = f"{tracer_bin}_test.npz" if tracer_bin else "test.npz"
    dirs = [split_path]
    info = os.path.join(split_path, "scale_info.json")
    if os.path.exists(info):
        with open(info) as f:
            source = json.load(f).get("source_dir")
        if source:
            dirs += [source, os.path.join(os.path.dirname(split_path.rstrip("/")),
                                          os.path.basename(source.rstrip("/")))]
    for d in dirs:
        f = os.path.join(d, name)
        if not os.path.exists(f):
            continue
        a = np.load(f, allow_pickle=True)
        if "from_cosmo_samples" not in a.files:
            continue
        if a["x"].shape != x_raw.shape or not np.array_equal(a["x"].astype(np.float32), x_raw):
            print(f"Sample source in {f} is for different rows; not used.")
            continue
        return a["from_cosmo_samples"].astype(bool)
    return None


def _sampling_figure(save_path, timestamp, x_raw, param_names, y_true, target_names,
                     from_samples, who, src):
    """Where the test rows sit, and why: each target's true value against Om.

    Rows are the targets. The first column colors each row by where its
    cosmology came from: the cosmology-sample file (a tempered posterior, so a
    dense band) or the uniform draw over the prior box (a sparse spread over
    the whole box). Each further column colors the same points by one other
    cosmology input, which shows what moves the sparse rows off the dense band
    (for BAO, sigma scales as 1/hrdrag, and the uniform draws mostly have large
    hrdrag). Om is derived from omega_cdm, omega_b and h when it is not an input.
    """
    names = list(param_names)
    if "Om" in names:
        om, om_label = x_raw[:, names.index("Om")], "Om"
    elif {"omega_cdm", "omega_b", "h"} <= set(names):
        h = x_raw[:, names.index("h")]
        om = (x_raw[:, names.index("omega_cdm")] + x_raw[:, names.index("omega_b")]) / h**2
        om_label = "Om (derived)"
    else:
        return
    others = [n for n in names
              if n not in ("Om", "N_tracers") and not n.startswith("tracer_")]
    ncol, nrow = 1 + len(others), len(target_names)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol + 1.0, 3.2 * nrow + 1.0),
                             squeeze=False, sharex=True)
    frac = float(np.mean(from_samples))
    for r, t in enumerate(target_names):
        y = y_true[:, r]
        v = y[np.isfinite(y)]
        logy = v.size > 0 and v.min() > 0 and v.max() / v.min() > 30
        ax = axes[r, 0]
        for m, color, label in ((from_samples, "#4a90d9", f"cosmology samples ({frac:.0%})"),
                                (~from_samples, "#f28e2b", f"uniform over the prior box ({1 - frac:.0%})")):
            ax.scatter(om[m], y[m], s=2, color=color, linewidths=0, rasterized=True, label=label)
        ax.set_ylabel(f"true {t}", fontsize=8)
        if r == 0:
            ax.set_title("sample source", fontsize=9)
            ax.legend(fontsize=7, markerscale=4, loc="best")
        for c, n in enumerate(others, start=1):
            ax = axes[r, c]
            cv = x_raw[:, names.index(n)]
            pos = cv[np.isfinite(cv)]
            norm = (matplotlib.colors.LogNorm(pos.min(), pos.max())
                    if pos.size and pos.min() > 0 and pos.max() / pos.min() > 30 else None)
            sc = ax.scatter(om, y, s=2, c=cv, cmap="viridis", norm=norm, linewidths=0,
                            rasterized=True)
            fig.colorbar(sc, ax=ax, label=n, fraction=0.05, pad=0.02)
            if r == 0:
                ax.set_title(f"colored by {n}", fontsize=9)
            ax.tick_params(labelleft=False)
            ax.sharey(axes[r, 0])
        if logy:
            axes[r, 0].set_yscale("log")
    for ax in axes[-1]:
        ax.set_xlabel(om_label)
    fig.suptitle(f"test rows by sample source: true value vs Om  ({src})\n{who}", fontsize=11)
    fig.tight_layout()
    out = os.path.join(save_path, f"eval_sampling_{timestamp}.png")
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved sampling plot to: {out}")


# (dots, lines) per model in a per-input figure: each model's median and p90
# lines are a darker shade of its dot color.
_MODEL_COLORS = [("#4a90d9", "#0b3d91"), ("#f28e2b", "#b34700"),
                 ("#59a14f", "#1e5c1a"), ("#b07aa1", "#5e2f55")]


def _bold_text(label):
    """``_bold`` for free text: escapes what mathtext would otherwise interpret."""
    out = label.replace("$", "").replace("\\", "").replace("-", "\u2010")
    for ch in "_#%&{}":
        out = out.replace(ch, "\\" + ch)
    return _bold(out.replace(" ", "\\ "))


def _per_input_figures(save_path, timestamp, x_raw, param_names, y_true, y_pred,
                       target_names, who, src, model_desc=""):
    """One figure per input: every target's true value, prediction, |error| and
    |error|/|true| against that input alone.

    ``y_pred`` is one model's predictions, or ``{label: predictions}`` to overlay
    several models scored on the same rows (``model_desc`` then a matching
    ``{label: description}``). Each model gets its own dot color, and its median
    and p90 lines a darker shade of it.

    Rows: true, predicted (on the true row's y axis), |pred - true|,
    |pred - true| / |true|. Columns are the targets; sigma_ targets and the rest
    form separate groups. Each target's true and predicted panels share a y axis
    (the rho_ group shares one across all its targets, all being on [-1, 1]);
    each error row shares one y axis per group. The error rows carry
    the binned median and 90th percentile along the input (exact-zero errors
    included), so trends read off the lines rather than off the faint points. Relative error on a
    rho_ target diverges where rho crosses zero; read rho on the |error| row.

    When the network takes omega_cdm, omega_b and h instead of Om, an Om figure is
    added too, its title and axis labels marking Om as derived.
    """
    # (name, values, note): note is empty for a network input and says how a
    # derived axis is computed, so a figure never passes one off as an input.
    inputs = [(name, x_raw[:, i], "") for i, name in enumerate(param_names)]
    if "Om" not in param_names and {"omega_cdm", "omega_b", "h"} <= set(param_names):
        h = x_raw[:, param_names.index("h")]
        om = (x_raw[:, param_names.index("omega_cdm")]
              + x_raw[:, param_names.index("omega_b")]) / h**2
        inputs.append(("Om", om, "derived: (omega_cdm + omega_b) / h^2, not a network input"))

    def wide_positive(v):
        v = v[np.isfinite(v)]
        return v.size > 0 and v.min() > 0 and v.max() / v.min() > 30

    sig = [j for j, t in enumerate(target_names) if t.startswith("sigma_")]
    rest = [j for j in range(len(target_names)) if j not in sig]
    groups = [g for g in (sig, rest) if g]
    # rho_ targets all live on [-1, 1], so their value rows share one axis and
    # their panels sit close together; every other target differs in scale, so
    # each of its value columns gets its own axis (and tick labels) and wider
    # gaps. Every panel is square.
    is_rho = [all(target_names[j].startswith("rho_") for j in g) for g in groups]
    preds = y_pred if isinstance(y_pred, dict) else {"": y_pred}
    descs = model_desc if isinstance(model_desc, dict) else {"": model_desc}
    if len(preds) > len(_MODEL_COLORS):
        raise ValueError(f"at most {len(_MODEL_COLORS)} models per figure, got {len(preds)}")
    dot = {m: _MODEL_COLORS[k][0] for k, m in enumerate(preds)}
    line_color = {m: _MODEL_COLORS[k][1] for k, m in enumerate(preds)}
    err = {m: np.abs(p - y_true) for m, p in preds.items()}
    rel = {m: e / np.maximum(np.abs(y_true), 1e-12) for m, e in err.items()}
    # The true row is shared by every model, so it is drawn once, in gray.
    rows = [("true", {None: y_true}), ("predicted", preds),
            ("|pred - true|", err), ("|pred - true| / |true|", rel)]
    handles = [Line2D([], [], color=line_color[m], marker="o", mfc=dot[m], mec=dot[m],
                      ms=6, lw=1.6, label=m) for m in preds if m]
    handles += [Line2D([], [], color=line_color[m] if len(preds) == 1 else "0.2",
                       ls=ls, lw=1.6, label=lab)
                for m in list(preds)[:1] for ls, lab in (("-", "median"), ("--", "p90"))]
    for name, xv, note in inputs:
        logx = wide_positive(xv)
        edges = (np.geomspace(xv.min(), xv.max(), 21) if logx
                 else np.linspace(xv.min(), xv.max(), 21))
        centers = np.sqrt(edges[:-1] * edges[1:]) if logx else 0.5 * (edges[:-1] + edges[1:])
        which = np.clip(np.digitize(xv, edges) - 1, 0, len(centers) - 1)
        row_h = 2.4
        widths = [len(g) * (2.5 if rho else 2.9) for g, rho in zip(groups, is_rho)]
        fig = plt.figure(figsize=(sum(widths) + 1.0 * (len(groups) - 1) + 0.8,
                                  4 * row_h + 1.2 + 0.25 * len(descs)))
        outer = fig.add_gridspec(1, 2 * len(groups) - 1, wspace=0.0,
                                 width_ratios=sum(([w, 1.0] for w in widths), [])[:-1])
        ax_of = {}
        for gi, (g, rho) in enumerate(zip(groups, is_rho)):
            inner = outer[0, 2 * gi].subgridspec(4, len(g), hspace=0.12,
                                                 wspace=0.08 if rho else 0.3)
            for c, j in enumerate(g):
                for r in range(4):
                    ax_of[r, j] = fig.add_subplot(inner[r, c])
                    ax_of[r, j].set_box_aspect(1)
        for g in groups:
            lead = g[0]
            # Value rows: the rho_ group shares one axis, other targets one per
            # column (true and predicted together). Error rows: one per group.
            rho_group = is_rho[groups.index(g)]
            for j in g:
                ref_col = lead if rho_group else j
                for r, ref in ((0, (0, ref_col)), (1, (0, ref_col)),
                               (2, (2, lead)), (3, (3, lead))):
                    if (r, j) != ref:
                        ax_of[r, j].sharey(ax_of[ref])
            for r, (label, series) in enumerate(rows):
                for j in g:
                    ax = ax_of[r, j]
                    for m, vals in series.items():
                        v = vals[:, j]
                        # Exact-zero errors (float32 ties) have no place on a log axis.
                        keep = np.ones(len(v), bool) if r < 2 else v > 0
                        ax.scatter(xv[keep], v[keep], s=2, alpha=0.25 if len(preds) == 1 else 0.2,
                                   color=dot.get(m, "0.35"), linewidths=0, rasterized=True)
                    # Lines after every model's dots, so no model's points hide them.
                    for m, vals in series.items() if r >= 2 else ():
                        v = vals[:, j]
                        for q, ls in ((50, "-"), (90, "--")):
                            line = [np.percentile(v[which == b], q) if np.any(which == b)
                                    else np.nan for b in range(len(centers))]
                            ax.plot(centers, line, color=line_color[m], lw=1.6, ls=ls)
                    if r >= 2 or wide_positive(y_true[:, g if rho_group else [j]].ravel()):
                        ax.set_yscale("log")
                    if logx:
                        ax.set_xscale("log")
                    if r == 0:
                        ax.set_title(target_names[j], fontsize=9)
                    if j == lead:
                        ax.set_ylabel(label, fontsize=8)
                    elif r >= 2 or rho_group:
                        ax.tick_params(labelleft=False)
                    if r < 3:
                        ax.tick_params(labelbottom=False)
                    else:
                        ax.set_xlabel(f"{name} (derived)" if note else name)
        head = (f"per-target value and error vs {name} [{note}]  ({src})" if note
                else f"per-target value and error vs {name}  ({src})")
        models = [f"{_bold_text(m) if m else _bold('model')}: {d}" for m, d in descs.items() if d]
        title = "\n".join([head, who] + models)
        # Legend just above the panel titles; the title block sits above it.
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.9),
                   ncol=len(handles), fontsize=9, frameon=False)
        fig.suptitle(title, fontsize=11, y=0.93, va="bottom")
        out = os.path.join(save_path, f"eval_vs_{name}_{timestamp}.png")
        fig.savefig(out, dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved per-input plot to: {out}")


def compare_runs(model_paths, labels, save_path=None, analysis="shapefit",
                 tracer_bin=None, data_dir=None):
    """Overlay several trained models on one set of per-input figures.

    Every model is scored on the FIRST model's held-out test split (``data_dir``
    overrides it), so all of them are judged on the same rows. They must predict
    the same quantity -- two quantities' labels differ by tens of percent, which
    would show up here as emulator error -- and take the same inputs. Writes
    ``eval_vs_<input>_<timestamp>.png`` (see ``_per_input_figures``) to
    ``save_path``, default ``plots/<analysis>_eval_compare_<tracer>/``.
    """
    if len(labels) != len(model_paths):
        raise ValueError(f"{len(labels)} labels for {len(model_paths)} models")
    if len(set(labels)) != len(labels):
        raise ValueError(f"labels must be distinct, got {labels}")
    ckpts = [torch.load(p, map_location="cpu", weights_only=False) for p in model_paths]
    quantities = {c.get("quantity") for c in ckpts}
    if len(quantities) > 1:
        raise ValueError(f"the models predict different quantities {sorted(map(str, quantities))}")
    quantity = quantities.pop() or ("config" if analysis == "bao" else "covar")
    first = ckpts[0]
    for c in ckpts:
        if c.get("quantity") is not None:
            check_checkpoint_coords(c, quantity, analysis)
        if list(c["target_names"]) != list(first["target_names"]):
            raise ValueError(f"the models predict different targets: {list(c['target_names'])} "
                             f"vs {list(first['target_names'])}")

    x_raw, y_true, split_targets, split_params, split_path = _load_test_split(
        first, analysis, quantity, tracer_bin, data_dir=data_dir)
    target_names = list(first["target_names"])
    if list(split_targets) != target_names:
        raise ValueError(f"test split targets {split_targets} != model targets {target_names}")
    for lab, c in zip(labels, ckpts):
        if list(c["param_names"]) != list(split_params):
            raise ValueError(f"{lab} takes inputs {list(c['param_names'])}, the test split "
                             f"has {list(split_params)}")
    y_true = unscale_targets(y_true, first.get("scale_expressions") or [], x_raw,
                             split_params, target_names)

    preds, descs = {}, {}
    for lab, c in zip(labels, ckpts):
        pred = predict(c, x_raw)
        preds[lab] = np.stack([pred[t] for t in target_names], axis=-1)
        descs[lab] = model_label(c.get("architecture", "model"), c.get("model_kwargs") or {})
        if c.get("epoch") is not None:
            descs[lab] += f", epoch {c['epoch']}"

    if save_path is None:
        save_path = os.path.join(plots_dir(), f"{analysis}_eval_compare_{tracer_bin or 'all'}")
    os.makedirs(save_path, exist_ok=True)
    who = _run_descriptor(first, analysis, quantity, tracer_bin, split_path)
    _per_input_figures(save_path, datetime.now().strftime('%Y%m%d_%H%M%S'), x_raw,
                       list(split_params), y_true, preds, target_names, who,
                       f"test split of {labels[0]}, n={len(y_true)}", descs)


def _run_model_path(run_id, analysis):
    """(model_best.pt, artifact dir) of an MLflow run."""
    import mlflow
    mlflow.set_tracking_uri(util_mlflow_tracking_uri(analysis))
    artifact_uri = mlflow.get_run(run_id).info.artifact_uri
    if artifact_uri.startswith("file://"):
        artifact_uri = artifact_uri[7:]
    return os.path.join(artifact_uri, "checkpoints", "model_best.pt"), artifact_uri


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
    parser.add_argument("--compare", nargs="+", metavar="RUN_ID", default=None,
                        help="Instead of evaluating one model, overlay two to four MLflow runs "
                             "on one set of per-input figures, scored on the first run's test "
                             "split (--tracer-bin picks the tracer's split, --data-dir "
                             "overrides the dataset). The runs must predict the same quantity "
                             "from the same inputs. Figures go to --save-path, default "
                             "plots/<analysis>_eval_compare_<tracer>/.")
    parser.add_argument("--labels", nargs="+", default=None,
                        help="With --compare: one legend label per run, in order. "
                             "Default: the first 8 characters of each run ID.")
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
    parser.add_argument("--rtol", type=float, default=2e-3,
                        help="Pass/fail threshold for sigma_* targets, on RELATIVE error |Δ|/σ "
                             "(default: 2e-3). Not used for rho_*.")
    parser.add_argument("--atol", type=float, default=2e-3,
                        help="Pass/fail threshold for rho_* targets, on ABSOLUTE error |Δ| "
                             "(default: 2e-3). Not used for sigma_*.")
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
             "XiSigmaGenerator), 'fourier' / 'fourier_thetacoords' (windowed Fourier "
             "Fisher in DESI's fiducial / theta's coordinates) or 'covar' "
             "(unwindowed Fourier Fisher). For "
             "shapefit: 'covar' / 'covar_thetacoords' (windowed Fisher in DESI's "
             "fiducial / theta's coordinates) or 'mean'. Pass explicitly only to override.",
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
        default="relerr,passfail",
        help="Triangle-plot coloring mode(s), comma-separated. Rendering each extra "
             "mode is near-free once the sample is drawn, so the default renders both "
             "'relerr' (continuous rel-error shading, threshold-free) and 'passfail' "
             "(each target judged on its own scale: σ fails if |Δ|/σ > rtol, ρ if "
             "|Δ| > atol; the targets triangle counts only each panel's own targets). "
             "Pass e.g. 'relerr' for just one.",
    )
    args = parser.parse_args()
    triangle_modes = [m.strip() for m in args.triangle_color.split(",") if m.strip()]
    _valid = {"relerr", "passfail"}
    _bad = set(triangle_modes) - _valid
    if _bad:
        parser.error(f"--triangle-color: unknown mode(s) {sorted(_bad)}; choose from {sorted(_valid)}")

    if args.compare is not None:
        if not 2 <= len(args.compare) <= len(_MODEL_COLORS):
            parser.error(f"--compare takes 2 to {len(_MODEL_COLORS)} run IDs")
        labels = args.labels or [r[:8] for r in args.compare]
        if len(labels) != len(args.compare):
            parser.error("--labels needs one label per --compare run")
        compare_runs([_run_model_path(r, args.analysis)[0] for r in args.compare], labels,
                     save_path=args.save_path, analysis=args.analysis,
                     tracer_bin=args.tracer_bin, data_dir=args.data_dir)
        return
    if args.labels is not None:
        parser.error("--labels needs --compare")

    if args.run_id is not None:
        model_path, artifact_uri = _run_model_path(args.run_id, args.analysis)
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
        tracer_bin=args.tracer_bin,
        min_decades=args.min_decades,
        triangle_color=triangle_modes,
    )


if __name__ == "__main__":
    main()
