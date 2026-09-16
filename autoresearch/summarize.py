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
    (`--band Om:0.25,0.45`). That matters because "the band" is not a universal
    idea: bao base samples Om directly, base_omegak_w_wa needs a joint region in
    (Om, Ok, w0, wa), and shapefit has no Om column at all -- Om is
    (omega_cdm+omega_b)/h^2 there. Baking one interval on one named input into a
    stored schema would have quietly answered a different question for each.

Scoring a checkpoint (`--score`) recomputes physical-unit error from the deployed
model and its own test split, which is what architecture decisions actually rest
on -- and is comparable across drivers, unlike MAE/RMSE.

Usage:
    python summarize.py --exp probe_config_seeds
    python summarize.py --exp probe_config_seeds --group dim --band Om:0.25,0.45
    python summarize.py --score models/dr1/base/config/v6_cprobe32 \
        --data training_data/dr1/base/config/v6_cprobe32 --tracer LRG2
"""
import argparse
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util import (  # noqa: E402
    build_model,
    emulator_error_summary,
    mlflow_tracking_uri,
    transform_emulator_targets_inverse,
    unscale_targets,
)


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
    model = build_model(
        analysis=ck.get("analysis", "bao"), architecture=ck.get("architecture", "resnet"),
        in_dim=len(pn), out_dim=len(tn), hidden_dim=ck["hidden_dim"],
        n_hidden=ck["n_hidden"], dropout=ck.get("dropout", 0.0), expand=ck.get("expand", 4))
    model.load_state_dict(ck["state_dict"])
    model.eval()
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
    if band:
        name, lo, hi = band
        if name not in pn:
            print(f"  [band] '{name}' is not an input here ({pn}); full box only.")
        else:
            col = x[:, pn.index(name)]
            m = (col >= lo) & (col < hi)
            if m.any():
                bsum = emulator_error_summary(pred[m], y[m], tn)
    meta = {"dim": ck["hidden_dim"], "blocks": ck["n_hidden"],
            "expand": ck.get("expand", 4),
            "params": sum(p.numel() for p in model.parameters()),
            "architecture": ck.get("architecture", "resnet")}
    return full, bsum, meta


def _parse_band(spec):
    if not spec or spec.lower() == "none":
        return None
    name, rng = spec.split(":", 1)
    lo, hi = (float(v) for v in rng.split(","))
    return name, lo, hi


def from_mlflow(exp_name, analysis, group_by, metrics):
    """Group an experiment's runs by a logged param and report mean +- half-range."""
    import mlflow

    mlflow.set_tracking_uri(mlflow_tracking_uri(analysis))
    exps = [e for e in mlflow.search_experiments() if e.name == exp_name]
    if not exps:
        raise SystemExit(f"no MLflow experiment named {exp_name!r}")
    runs = []
    for e in exps:   # a name can be duplicated by a race between concurrent launches
        runs += mlflow.search_runs(experiment_ids=[e.experiment_id], output_format="list")
    if not runs:
        raise SystemExit(f"experiment {exp_name!r} has no runs")

    groups = defaultdict(list)
    for r in runs:
        groups[r.data.params.get(group_by, "?")].append(r)

    keys = sorted(groups, key=lambda k: (len(k), k))
    auto = metrics or sorted({m for r in runs for m in r.data.metrics
                              if m.endswith(("_band_p50", "_band_p90", "phys", "best_score"))})
    if not auto:
        auto = sorted({m for r in runs for m in r.data.metrics})[:6]
    print(f"{exp_name}: {len(runs)} runs grouped by {group_by}\n")
    print(f"{group_by:>10} {'n':>3}  " + "  ".join(f"{m[:26]:>26}" for m in auto))
    for k in keys:
        cells = []
        for m in auto:
            v = np.array([r.data.metrics[m] for r in groups[k] if m in r.data.metrics])
            cells.append(f"{v.mean():>12.5g} ±{(v.max() - v.min()) / 2:<12.3g}"
                         if v.size else f"{'-':>26}")
        print(f"{k:>10} {len(groups[k]):>3}  " + "  ".join(cells))
    print("\n± is half-range over runs in the group, NOT a standard error. "
          "program.md: differences inside seed scatter are not results.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="bao")
    ap.add_argument("--exp", help="MLflow experiment to summarise.")
    ap.add_argument("--group", default="dim", help="Logged param to group runs by.")
    ap.add_argument("--metric", action="append", default=[],
                    help="Metric to report (repeatable). Default: the band/phys ones.")
    ap.add_argument("--score", nargs="+", default=[],
                    help="Deployed checkpoint DIRECTORIES to score directly, for runs "
                         "whose metrics predate MLflow logging.")
    ap.add_argument("--data", nargs="+", default=[],
                    help="Matching test-split directories for --score (or one, reused).")
    ap.add_argument("--tracer", default="LRG2")
    ap.add_argument("--band", default="Om:0.25,0.45",
                    help="NAME:LO,HI region of interest, chosen at report time; "
                         "'none' for full box only. There is no universal choice -- "
                         "see the module docstring.")
    args = ap.parse_args()
    band = _parse_band(args.band)

    if args.score:
        datas = args.data or []
        if len(datas) == 1:
            datas = datas * len(args.score)
        if len(datas) != len(args.score):
            raise SystemExit("--data must be given once, or once per --score entry")
        print(f"{'checkpoint':<28}{'arch':>10}{'params':>9}  {'target':<20}"
              f"{'p50':>10}{'p90':>10}{'band p50':>10}{'band p90':>10}")
        for cdir, ddir in zip(args.score, datas):
            full, bsum, meta = score_checkpoint(
                os.path.join(cdir, f"{args.tracer}.pt"), ddir, args.tracer, band)
            arch = f"{meta['dim']},{meta['blocks']},{meta['expand']}"
            for t, st in full.items():
                b = (bsum or {}).get(t, {})
                print(f"{os.path.basename(cdir):<28}{arch:>10}{meta['params']:>9}  {t:<20}"
                      f"{100 * st['p50']:>9.4f}%{100 * st['p90']:>9.4f}%"
                      + (f"{100 * b['p50']:>9.4f}%{100 * b['p90']:>9.4f}%" if b
                         else f"{'-':>10}{'-':>10}"))
        return

    if not args.exp:
        raise SystemExit("give --exp (MLflow) or --score (checkpoints)")
    from_mlflow(args.exp, args.analysis, args.group, args.metric)


if __name__ == "__main__":
    main()
