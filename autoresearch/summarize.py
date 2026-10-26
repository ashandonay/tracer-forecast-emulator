"""Summarise a campaign's runs into the table you paste into experiments.md.

Raw results live in MLflow -- every `train.py` run, and every `validate.py` run
launched with `--mlflow-exp`. This reads them back and prints (or writes) a compact
comparison, so a campaign's prose cites something the code produced instead of
numbers retyped by hand. A fabricated parameter count sat in experiments.md for
half a day before anyone noticed; that is the failure this exists to prevent.

Deliberately a REPORT-TIME tool, not a storage format. Two consequences:

  * No schema to agree on. MLflow already stores whatever each driver logged, so
    adding a metric needs no migration here.
  * The region of interest is chosen when you ask, not when the run happened
    (`--band PARAM:LO,HI`, repeatable; a row must be inside every range). That
    matters because "the band" is not a universal idea: bao base samples Om
    directly, base_omegak_w_wa needs a joint region in (Om, Ok, w0, wa), and
    shapefit samples the full-shape basis and is judged in it (omega_cdm and h,
    not a derived Om). The default is util.DEFAULT_BANDS for --analysis. Baking
    one interval on one named input into a stored schema would have quietly
    answered a different question for each.

Scoring a checkpoint (`--score`) recomputes physical-unit error from the deployed
model and its own test split, which is what architecture decisions actually rest
on -- and is comparable across drivers, unlike MAE/RMSE.

Usage:
    python summarize.py --mlflow-exp probe_config_seeds
    python summarize.py --mlflow-exp probe_config_seeds --group width --band Om:0.25,0.45
    python summarize.py --analysis shapefit --score <ckpt_dir> --data <test_dir> --tracer LRG2
    python summarize.py --score models/dr1/base/config/v6_cprobe32 \
        --data training_data/dr1/base/config/v6_sigma_hrdrag_scaled --tracer LRG2

`--data` is the TEST SPLIT to score against, not the directory the checkpoint was
trained from. Architecture probes are usually run against throwaway copies of one
dataset (train.py writes its deploy checkpoint per --data-dir, so each probe needs
its own), and those copies get cleaned up while the checkpoints are kept. Point
`--data` at the canonical dataset: the test splits are identical, and scoring every
architecture on the same rows is what makes the comparison meaningful.
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util import (  # noqa: E402
    DEFAULT_BANDS,
    band_mask,
    emulator_error_summary,
    parse_band,
    load_model,
    mlflow_tracking_uri,
    model_label,
    plots_dir,
    transform_emulator_targets_inverse,
    unscale_targets,
)


def _per_sample_error(ckpt_path, data_dir, tracer):
    """(inputs, param_names, per-sample error per target, target names), physical units.

    Relative for sigma_*, absolute for rho_*, matching util.emulator_error_summary
    so a plot and a table of the same runs cannot disagree.
    """
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d = np.load(os.path.join(data_dir, f"{tracer}_test.npz"), allow_pickle=True)
    x, y = d["x"].astype(float), d["y"].astype(float)
    pn = [str(s_) for s_ in d["param_names"]]
    tn = [str(s_) for s_ in d["target_names"]]
    model = load_model(ck)
    xs = (x - ck["x_mu"].cpu().numpy()) / ck["x_sigma"].cpu().numpy()
    with torch.no_grad():
        out = model(torch.tensor(xs, dtype=torch.float32)).numpy()
    yt = out * ck["y_sigma"].cpu().numpy() + ck["y_mu"].cpu().numpy()
    lt = ck["y_linthresh"].cpu().numpy() if ck.get("y_linthresh") is not None else None
    pred = transform_emulator_targets_inverse(
        yt, tn, log_normalize=ck.get("log_normalize", False), y_linthresh=lt)
    ex = ck.get("scale_expressions") or []
    pred, y = unscale_targets(pred, ex, x, pn, tn), unscale_targets(y, ex, x, pn, tn)
    err = np.abs(pred - y)
    for j, t in enumerate(tn):
        if t.startswith("sigma"):
            err[:, j] /= np.abs(y[:, j])
    label = model_label(ck.get("architecture", "resnet"), ck["model_kwargs"])
    return x, pn, 100.0 * err, tn, label


def _wrap_title(head, context, width=78):
    """Head line plus a wrapped context banner, so a long banner cannot run off
    the canvas (matplotlib does not wrap titles)."""
    import textwrap
    if not context:
        return head
    return head + "\n" + "\n".join(textwrap.wrap(context, width=width))


def _context_label(fields, max_list=3):
    """One-line 'what data is this' banner for a figure title.

    `fields` maps label -> set of values. One value is shown plainly, a few are
    joined, more than that becomes "mixed". Mirrors the convention in plotting/
    (analysis, space, tracer, dataset on the title).

    A pooled field must still READ as pooled: the difference between one dataset
    and an average over several is the thing this banner exists to catch.
    """
    def _fmt(vals):
        if len(vals) <= max_list:
            return "/".join(vals)
        # Not a shared prefix: commonprefix maps {v3, v3_sigma_hrdrag_scaled} to
        # "v3", which is itself a real dataset -- the unscaled one, whose targets
        # differ by 10-1000x -- so a pooled figure would be labelled with one of
        # the two things it pooled and read as unpooled. A count is no better: a
        # number says nothing about what is in the mix. "mixed" says the field is
        # not summarisable and stops; the small-N branch above names values
        # outright, which is what catches a figure that pools by mistake.
        return "mixed"

    parts = []
    for name in ("analysis", "space", "tracer", "dataset", "epochs"):
        vals = sorted(v for v in fields.get(name, set()) if v not in (None, ""))
        if vals:
            parts.append(f"{name}={_fmt(vals)}")
    return "  ".join(parts)


def _numeric_key(k):
    """Sort key that orders numeric-looking labels numerically, others as text.

    MLflow params are strings, so a plain sort puts width in the order
    12, 24, 32, 48, 6, 64, 96 -- which silently draws a ladder plot as a zigzag
    doubling back on itself, and ranks a table's rows wrongly. Both looked
    plausible enough to miss on a first read.
    """
    try:
        return (0, float(k), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(k))


def plot_ladder(groups, metric, group_by, series_by, out_path, context="",
                marks=None):
    """Metric vs a grouping parameter, one line per series, seed spread as error bars.

    This is the campaign's headline view: whether two schedules give PARALLEL lines
    is the claim "the schedule is additive and does not interact with capacity", and
    that is a statement about curves, not about four numbers in a table.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    # The grouping param may be numeric (width, epochs) or categorical
    # (nn_model, data_dir). Numeric gets a log x-axis so a capacity ladder reads
    # as a curve; categorical gets evenly spaced ticks, since the labels have no
    # magnitude and pretending otherwise would invent one.
    all_keys = sorted({k for pts in groups.values() for k in pts}, key=_numeric_key)

    def _is_num(k):
        try:
            float(k)
            return True
        except (TypeError, ValueError):
            return False

    numeric = all(_is_num(k) for k in all_keys)
    pos = {k: (float(k) if numeric else i) for i, k in enumerate(all_keys)}

    for si, (sname, pts) in enumerate(
            sorted(groups.items(), key=lambda kv: _numeric_key(kv[0]))):
        xs = sorted(pts, key=_numeric_key)
        mu = [float(np.mean(pts[k])) for k in xs]
        half = [float((np.max(pts[k]) - np.min(pts[k])) / 2) for k in xs]
        n = [len(pts[k]) for k in xs]
        # Categorical groups are not ordered, so joining them with a line would
        # imply a trend between arbitrary neighbours. Markers only in that case.
        ax.errorbar([pos[k] for k in xs], mu, yerr=half, marker="o", capsize=3,
                    lw=1.6 if numeric else 0, linestyle="-" if numeric else "none",
                    elinewidth=1.2,  # lw=0 would otherwise erase the bars too
                    label=f"{series_by}={sname}" if series_by else None,
                    color=f"C{si}")
        for xv, yv, nn in zip(xs, mu, n):
            if nn == 1:
                ax.annotate("1 seed", (pos[xv], yv), textcoords="offset points",
                            xytext=(0, 8), fontsize=7, ha="center", color=f"C{si}")
        # Mark the point that was actually DEPLOYED. A ladder shows what was tried;
        # without this it does not show what shipped, which is the one thing a
        # reader coming back to the figure later most needs to know.
        want = (marks or {}).get(sname if series_by else "")
        if want is not None and want in pts:
            yv = float(np.mean(pts[want]))
            ax.plot([pos[want]], [yv], marker="*", ms=17, mfc="none", mew=1.8,
                    color=f"C{si}", zorder=5, linestyle="none")
            # Below the star and centred: a label beside the point collides with
            # the line, and one to the right runs off the canvas at the last point.
            ax.annotate(f"deployed {want} ({yv:.3g})", (pos[want], yv),
                        textcoords="offset points", xytext=(0, -20), fontsize=8,
                        color=f"C{si}", ha="center", fontweight="bold")
    if numeric:
        ax.set_xscale("log")
    else:
        ax.set_xticks(range(len(all_keys)))
        ax.set_xticklabels(all_keys, rotation=20, ha="right", fontsize=8)
        ax.set_xlim(-0.5, len(all_keys) - 0.5)
    ax.set_yscale("log")
    ax.margins(x=0.10, y=0.14)   # room for the deployed labels
    ax.set_xlabel(group_by)
    ax.set_ylabel(metric)
    ax.grid(True, which="both", alpha=0.25, lw=0.5)
    if series_by:
        ax.legend(frameon=False)
    ax.set_title(_wrap_title(
        f"best {metric} vs {group_by}  (bars = half-range over seeds)", context),
        fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path}")


def plot_bins(entries, bin_param, target, nbins, out_path, band=None,
              context=""):
    """Median error binned along one input, several checkpoints overlaid.

    The view that showed the config/fourier gap was present in EVERY Om bin and
    largest mid-range -- which falsified the no-detection-tail explanation that a
    summary statistic had made look obvious.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for i, (name, ckpt, ddir, tracer) in enumerate(entries):
        x, pn, err, tn, arch = _per_sample_error(ckpt, ddir, tracer)
        if bin_param not in pn:
            print(f"  [bins] '{bin_param}' is not an input for {name} ({pn}); skipped.")
            continue
        if target not in tn:
            print(f"  [bins] '{target}' is not a target for {name} ({tn}); skipped.")
            continue
        v = x[:, pn.index(bin_param)]
        j = tn.index(target)
        edges = np.percentile(v, np.linspace(0, 100, nbins + 1))
        cen, med = [], []
        for k in range(nbins):
            m = (v >= edges[k]) & (v <= edges[k + 1] if k == nbins - 1 else v < edges[k + 1])
            if m.sum() >= 10:
                cen.append(0.5 * (edges[k] + edges[k + 1]))
                med.append(float(np.median(err[m, j])))
        ax.plot(cen, med, marker="o", ms=3.5, lw=1.5, label=f"{name} ({arch})", color=f"C{i}")
    for name, lo, hi in band or []:
        if name == bin_param:   # only a range along this axis can be drawn on it
            ax.axvspan(lo, hi, color="0.85", zorder=0, label=f"{name} {lo:g}-{hi:g}")
    ax.set_yscale("log")
    ax.set_xlabel(bin_param)
    ax.set_ylabel(f"median error in {target} [%]")
    ax.grid(True, which="both", alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(_wrap_title(
        f"{target}: median error vs {bin_param} (equal-count bins)", context),
        fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"wrote {out_path}")


def score_checkpoint(ckpt_path, data_dir, tracer, band=None):
    """Physical-unit error for one deployed checkpoint on its own test split.

    Returns (full, band_summary, meta). Mirrors eval.py's decode path, including
    undoing scale_data.py's factor, so numbers are comparable between a scaled and
    an unscaled run of the same underlying data.
    """
    import torch

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d = np.load(os.path.join(data_dir, f"{tracer}_test.npz"), allow_pickle=True)
    x, y = d["x"].astype(float), d["y"].astype(float)
    pn = [str(s) for s in d["param_names"]]
    tn = [str(s) for s in d["target_names"]]
    model = load_model(ck)
    xs = (x - ck["x_mu"].cpu().numpy()) / ck["x_sigma"].cpu().numpy()
    with torch.no_grad():
        out = model(torch.tensor(xs, dtype=torch.float32)).numpy()
    yt = out * ck["y_sigma"].cpu().numpy() + ck["y_mu"].cpu().numpy()
    lt = ck["y_linthresh"].cpu().numpy() if ck.get("y_linthresh") is not None else None
    pred = transform_emulator_targets_inverse(
        yt, tn, log_normalize=ck.get("log_normalize", False), y_linthresh=lt)
    ex = ck.get("scale_expressions") or []
    pred, y = (unscale_targets(pred, ex, x, pn, tn), unscale_targets(y, ex, x, pn, tn))

    full = emulator_error_summary(pred, y, tn)
    bsum = None
    m = band_mask(x, pn, band)
    if m is not None and m.any():
        bsum = emulator_error_summary(pred[m], y[m], tn)
    meta = {"model": model_label(ck.get("architecture", "resnet"), ck["model_kwargs"]),
            "params": sum(p.numel() for p in model.parameters())}
    return full, bsum, meta


# The sigma-only score was logged as `phys` until the covariance score joined it.
_OLD_METRIC_NAMES = {"epoch_sigma_score": "epoch_phys_score",
                     "epoch_train_sigma_score": "epoch_train_phys_score"}


def metric_value(run, key, agg="min"):
    """A run's value for `key`, aggregated over its logged HISTORY.

    MLflow's `run.data.metrics` holds only the LAST value logged for a key, and
    train.py logs `epoch_sigma_score` every epoch -- so the default view reports the
    FINAL epoch, while the deployed checkpoint is the BEST one. Every metric here is
    an error, so `min` is the meaningful summary; `last` reproduces the raw MLflow
    value and `max` exists for completeness.

    Runs from before 2026-10-26 logged the sigma score as `epoch_phys_score`; a key
    in `_OLD_METRIC_NAMES` falls back to its old name, so old and new runs share a view.
    """
    if key not in run.data.metrics and _OLD_METRIC_NAMES.get(key) in run.data.metrics:
        key = _OLD_METRIC_NAMES[key]
    if agg == "last":
        return run.data.metrics.get(key)
    if key not in run.data.metrics:
        return None
    from mlflow.tracking import MlflowClient

    hist = MlflowClient().get_metric_history(run.info.run_id, key)
    if not hist:
        return None
    vals = [h.value for h in hist]
    return min(vals) if agg == "min" else max(vals)


def _load_runs(exp_names, analysis, where, include_running=False):
    """Runs from one or more experiments, filtered by logged params."""
    import mlflow

    mlflow.set_tracking_uri(mlflow_tracking_uri(analysis))
    wanted = dict(w.split("=", 1) for w in where)
    runs = []
    for name in exp_names:
        # A name can be duplicated by a race between concurrent launches, so match
        # every experiment carrying it rather than the first.
        exps = [e for e in mlflow.search_experiments() if e.name == name]
        if not exps:
            raise SystemExit(f"no MLflow experiment named {name!r}")
        for e in exps:
            runs += mlflow.search_runs(experiment_ids=[e.experiment_id],
                                       output_format="list")
    if wanted:
        runs = [r for r in runs
                if all(r.data.params.get(k) == v for k, v in wanted.items())]
    # An in-progress run's best-so-far is not its result: a 40000-epoch job read at
    # epoch 15000 plots as if it had finished, and these runs improve to the last
    # epoch. Drop them unless asked, and say so rather than silently.
    live = [r for r in runs if r.info.status != "FINISHED"]
    if live and not include_running:
        print(f"  [runs] excluding {len(live)} unfinished run(s) "
              f"({', '.join(sorted({r.data.params.get('data_dir', '?') for r in live}))})"
              f"; --include-running to keep them.")
        runs = [r for r in runs if r.info.status == "FINISHED"]
    if not runs:
        raise SystemExit(f"no finished runs in {exp_names} matching {wanted or '{}'}")
    return runs


def from_mlflow(exp_names, analysis, group_by, metrics, where, agg="min",
                include_running=False):
    """Group runs by a logged param and report mean +- half-range."""
    runs = _load_runs(exp_names, analysis, where, include_running)

    groups = defaultdict(list)
    for r in runs:
        groups[r.data.params.get(group_by, "?")].append(r)

    keys = sorted(groups, key=_numeric_key)
    auto = metrics or sorted({m for r in runs for m in r.data.metrics
                              if m.endswith(("_band_p50", "_band_p90", "phys", "best_score"))})
    if not auto:
        auto = sorted({m for r in runs for m in r.data.metrics})[:6]
    print(f"{'+'.join(exp_names)}: {len(runs)} runs grouped by {group_by}\n")
    print(f"{group_by:>10} {'n':>3}  " + "  ".join(f"{m[:26]:>26}" for m in auto))
    for k in keys:
        cells = []
        for m in auto:
            v = np.array([x for x in (metric_value(r, m, agg) for r in groups[k])
                          if x is not None])
            cells.append(f"{v.mean():>12.5g} ±{(v.max() - v.min()) / 2:<12.3g}"
                         if v.size else f"{'-':>26}")
        print(f"{k:>10} {len(groups[k]):>3}  " + "  ".join(cells))
    print(f"\nmetric aggregated over each run's history with '{agg}' "
          f"({'best epoch -- matches the deployed checkpoint' if agg == 'min' else agg}).")
    print("± is half-range over runs in the group, NOT a standard error. "
          "program.md: differences inside seed scatter are not results.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="bao")
    # extend, not the default store: with plain nargs="+", repeating the flag
    # keeps only the last value, and a figure then quietly plots half the runs it
    # claims to. Both spellings now accumulate.
    ap.add_argument("--mlflow-exp", action="extend", nargs="+", default=[],
                    help="MLflow experiment(s) to summarise, as `--mlflow-exp A B` "
                         "or `--mlflow-exp A --mlflow-exp B`. Several are pooled, "
                         "so a comparison spanning campaigns (e.g. one experiment "
                         "per schedule) can be plotted as one figure.")
    ap.add_argument("--where", action="append", default=[], metavar="PARAM=VALUE",
                    help="Keep only runs whose logged PARAM equals VALUE (repeatable). "
                         "Needed when an experiment pools quantities or datasets.")
    ap.add_argument("--group", default="width", help="Logged param to group runs by.")
    ap.add_argument("--metric", action="append", default=[],
                    help="Metric to report (repeatable). Default: the band/phys ones.")
    ap.add_argument("--score", nargs="+", default=[],
                    help="Deployed checkpoint DIRECTORIES to score directly, for runs "
                         "whose metrics predate MLflow logging.")
    ap.add_argument("--data", nargs="+", default=[],
                    help="Matching test-split directories for --score (or one, reused).")
    ap.add_argument("--tracer", default="LRG2")
    ap.add_argument("--plot-ladder", nargs="?", const="auto", default=None,
                    help="Plot --metric against --group (log-log), one line per "
                         "--series, error bars = half-range over seeds. Give a path, "
                         "or pass the flag bare to write into the repo plots/ dir.")
    ap.add_argument("--series", default=None,
                    help="Second logged param to split --plot-ladder into lines "
                         "(e.g. 'epochs' to see whether schedules give parallel curves).")
    ap.add_argument("--plot-bins", nargs="?", const="auto", default=None,
                    help="Plot median error along --bin-param for every --score "
                         "checkpoint, overlaid. Reveals whether a gap is a tail or "
                         "is present everywhere.")
    ap.add_argument("--bin-param", default="Om", help="Input to bin --plot-bins along.")
    ap.add_argument("--bin-target", default=None,
                    help="Target to plot for --plot-bins (default: first sigma_*).")
    ap.add_argument("--nbins", type=int, default=10)
    ap.add_argument("--include-running", action="store_true",
                    help="Keep runs that have not finished. Their best-so-far is not "
                         "their result -- these schedules improve to the last epoch.")
    ap.add_argument("--metric-agg", choices=("min", "last", "max"), default="min",
                    help="How to reduce a metric logged once per epoch. Default 'min' "
                         "= the best epoch, matching the DEPLOYED checkpoint; 'last' "
                         "is MLflow's raw final-epoch value, which is not what ships.")
    ap.add_argument("--mark", action="append", default=[], metavar="[SERIES=]VALUE",
                    help="Star the point that was deployed, e.g. --mark config=24 "
                         "--mark fourier=64 (or just --mark 24 with no --series). A "
                         "ladder shows what was TRIED; this shows what shipped.")
    ap.add_argument("--band", action="append", default=None, metavar="PARAM:LO,HI",
                    help="Region of interest, chosen at report time; repeatable, a "
                         "row must be inside every range. Default util.DEFAULT_BANDS "
                         "for --analysis; 'none' for full box only. There is no "
                         "universal choice -- see the module docstring.")
    args = ap.parse_args()
    band = parse_band(args.band if args.band is not None
                      else DEFAULT_BANDS.get(args.analysis))

    def _out(flag, stem):
        return str(plots_dir() / stem) if flag == "auto" else flag

    if args.plot_bins:
        if not args.score:
            raise SystemExit("--plot-bins needs --score (and --data)")
        datas = args.data or []
        if len(datas) == 1:
            datas = datas * len(args.score)
        if len(datas) != len(args.score):
            raise SystemExit("--data must be given once, or once per --score entry")
        target = args.bin_target
        if target is None:
            probe = np.load(os.path.join(datas[0], f"{args.tracer}_test.npz"),
                            allow_pickle=True)
            target = next(str(t) for t in probe["target_names"]
                          if str(t).startswith("sigma"))
        entries = [(os.path.basename(c), os.path.join(c, f"{args.tracer}.pt"), d,
                    args.tracer) for c, d in zip(args.score, datas)]
        import torch as _torch
        ctx = {"analysis": set(), "space": set(), "tracer": {args.tracer},
               "dataset": set()}
        for cdir, ddir in zip(args.score, datas):
            ck = _torch.load(os.path.join(cdir, f"{args.tracer}.pt"),
                             map_location="cpu", weights_only=False)
            ctx["analysis"].add(ck.get("analysis", "bao"))
            ctx["space"].add(ck.get("quantity"))
            ctx["dataset"].add(os.path.basename(os.path.normpath(ddir)))
        plot_bins(entries, args.bin_param, target, args.nbins,
                  _out(args.plot_bins, f"summarize_bins_{args.tracer}_{target}.png"),
                  band=band, context=_context_label(ctx))
        return

    if args.plot_ladder:
        if not args.mlflow_exp:
            raise SystemExit("--plot-ladder reads an MLflow experiment; "
                             "give --mlflow-exp")
        runs = _load_runs(args.mlflow_exp, args.analysis, args.where,
                          args.include_running)
        metric = (args.metric or ["epoch_sigma_score"])[0]
        groups = defaultdict(lambda: defaultdict(list))
        for r in runs:
            val = metric_value(r, metric, args.metric_agg)
            g = r.data.params.get(args.group)
            if val is None or g is None:
                continue
            s_ = r.data.params.get(args.series, "") if args.series else ""
            groups[s_][g].append(val)
        if not groups:
            raise SystemExit(f"no runs have both metric {metric!r} and "
                             f"param {args.group!r}")
        # What data these runs are FROM, so the figure is self-describing when it
        # leaves this terminal. Anything already on an axis (the --group param, and
        # --series) is skipped: repeating it in the banner is noise.
        ctx = {"analysis": set(), "space": set(), "tracer": set(),
               "dataset": set(), "epochs": set()}
        for r in runs:
            pr = r.data.params
            ctx["analysis"].add(pr.get("analysis"))
            ctx["space"].add(pr.get("quantity"))
            ctx["tracer"].add(pr.get("tracer_bin") or pr.get("tracer"))
            ctx["dataset"].add(pr.get("data_dir"))
            ctx["epochs"].add(pr.get("epochs"))
        for on_axis in (args.group, args.series):
            ctx.pop({"quantity": "space", "tracer_bin": "tracer",
                     "data_dir": "dataset"}.get(on_axis, on_axis), None)
        plot_ladder(groups, metric, args.group, args.series,
                    _out(args.plot_ladder,
                         f"summarize_ladder_{'_'.join(args.mlflow_exp)}_{metric}.png"),
                    context=_context_label(ctx),
                    marks={(m.split("=", 1)[0] if "=" in m else ""):
                           (m.split("=", 1)[1] if "=" in m else m)
                           for m in args.mark})
        return

    if args.score:
        datas = args.data or []
        if len(datas) == 1:
            datas = datas * len(args.score)
        if len(datas) != len(args.score):
            raise SystemExit("--data must be given once, or once per --score entry")
        # One header line per checkpoint: the model label has no fixed width,
        # so it cannot be a table column.
        print(f"{'checkpoint / target':<28}"
              f"{'p50':>10}{'p90':>10}{'band p50':>10}{'band p90':>10}")
        for cdir, ddir in zip(args.score, datas):
            full, bsum, meta = score_checkpoint(
                os.path.join(cdir, f"{args.tracer}.pt"), ddir, args.tracer, band)
            print(f"{os.path.basename(cdir)}  {meta['model']}  ({meta['params']:,} params)")
            for t, st in full.items():
                b = (bsum or {}).get(t, {})
                # Relative error for sigma_*, absolute for everything else.
                f = ((lambda v: f"{100 * v:>9.4f}%") if t.startswith("sigma")
                     else (lambda v: f"{v:>10.2e}"))
                print(f"  {t:<26}{f(st['p50'])}{f(st['p90'])}"
                      + (f"{f(b['p50'])}{f(b['p90'])}" if b
                         else f"{'-':>10}{'-':>10}"))
        return

    if not args.mlflow_exp:
        raise SystemExit("give --mlflow-exp (MLflow) or --score (checkpoints)")
    from_mlflow(args.mlflow_exp, args.analysis, args.group, args.metric, args.where,
                args.metric_agg, args.include_running)


if __name__ == "__main__":
    main()
