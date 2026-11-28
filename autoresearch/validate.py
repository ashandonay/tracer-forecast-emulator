"""
Faithful validation driver: the production train.py schedule (10 cosine warm
restarts, warmup, AdamW, grad clip), with its values -- lr, restarts, gamma,
weight decay, batch, warmup, final LR -- read from the same
`<analysis>/model_config.yaml` block train.py uses (`--nn-model`, default the
`default` block where one exists; bao has none, so it keeps the constants below,
which equal its blocks). Until 2026-09-25 they were hardcoded to bao's values, so
a shapefit search silently ran gamma 0.85 against production's 0.5. `--analysis`
defaults to the analysis the data directory belongs to. Fast index-perm loop + fused AdamW are
math-neutral. Runs the FULL schedule (no early stop) and records each config's best
checkpoint per (config, seed) for a clean seed-sweep comparison.

Selection uses `--select-metric`, default **cov** -- the same metric train.py picks
its DEPLOYED checkpoint with. Until 2026-09-16 this harness selected on standardized
test_mse while production deployed on sigma, and on tail-heavy datasets the two rank
architectures in DIFFERENT ORDERS: the windowed-Fourier ladder scored its best
architecture as its worst and a net 3-6x weaker was promoted. `--select-metric
test_mse` restores the old behaviour for reproducing historical tables only.

This is the best architecture SCREEN available here, not an oracle: it reliably
excludes undercapacity, and it is NOT reliable for fine ranking between nearby
capacities. Differences smaller than the seed scatter (10-30% on BAO) mean nothing
without >=3 seeds, and program.md requires the promotion candidate and one neighbour
to be confirmed with a real train.py run. screen.py is a cruder pre-filter still.
Outputs go to the gitignored dev/ directory.

`--physical` additionally reports per-target error in PHYSICAL units (relative
for sigma_*, absolute for rho_*, via util.emulator_error_summary) on the same
best-epoch model. program.md requires the target-transform ("arm") decision to
be made in physical units -- the standardized test_mse is measured in whichever
target space is active, so the raw and symlog arms are NOT comparable on it --
and until now the sandbox offered no way to compute that, so the decision had to
be outsourced to full production A/B runs. `--band PARAM:LO,HI` (repeatable; a
row must be inside every range) restricts the secondary columns to a region of
interest in the analysis's OWN inputs -- default `util.DEFAULT_BANDS`: bao
Om 0.25-0.45, shapefit omega_cdm 0.1-0.2 and h 0.6-0.8 -- because these
emulators train over priors far wider than anyone forecasts in and the wide-box
tail dominates any unmasked statistic. A band naming an input that is not there
raises rather than quietly reporting the full box.

A config is a set of NAMED kwargs for a class in model.py -- `--arch` picks the
class (default ResNetRegressor), each token sets its constructor kwargs. The
driver never names them itself, so a new class or a new kwarg needs no edit here,
and the names a sweep uses are the names MLflow records and the names the
production YAML `model:` block takes on promotion.

Usage (from autoresearch/):
    CUDA_VISIBLE_DEVICES=0 python validate.py --out dev/validate.tsv \
        --seeds 0 123 7 width=24,n_blocks=6,expand=4 width=32,n_blocks=6,expand=4
    CUDA_VISIBLE_DEVICES=0 python validate.py --physical --out dev/v.tsv \
        --arch MyNewNet width=24,n_blocks=6,norm=layer
"""
import argparse, inspect, math, os, sys, time
import numpy as np
import torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prepare
from prepare import TOTAL_EPOCHS, IN_DIM, OUT_DIM, N_TRAIN, x_train, y_train, evaluate_test_mse
import model as arch_module
from tracer_forecast_emulator.util import (
    DEFAULT_BANDS,
    band_label,
    band_mask,
    covariance_layout,
    emulator_covariance_error,
    emulator_error_summary,
    parse_band,
    git_provenance as _git_provenance,
    load_scale_expressions,
    mlflow_tracking_uri,
    model_label,
    transform_emulator_targets_forward,
    transform_emulator_targets_inverse,
    unscale_targets,
)


def _decode_context():
    """Rebuild what is needed to map model output back to physical units.

    prepare.py is read-only and does not export its z-score statistics, so they
    are recomputed here from its own public loader and the same util transform it
    uses -- then CHECKED against prepare's standardized test tensor. If prepare's
    normalization ever changes, that check fails loudly instead of this silently
    scoring against a stale convention.
    """
    x_tr, y_tr, x_te, y_te, target_names = prepare.load_data()
    ln = prepare.LOG_NORMALIZE
    y_tr_t, linthresh = transform_emulator_targets_forward(
        y_tr, target_names, log_normalize=ln)
    y_te_t, _ = transform_emulator_targets_forward(
        y_te, target_names, log_normalize=ln, y_linthresh=linthresh)
    y_mu = y_tr_t.mean(axis=0, keepdims=True)
    y_sigma = np.maximum(
        y_tr_t.std(axis=0, keepdims=True),
        1e-6 * (y_tr_t.max(axis=0, keepdims=True) - y_tr_t.min(axis=0, keepdims=True)),
    ) + 1e-8

    recomputed = (y_te_t - y_mu) / y_sigma
    from prepare import y_test as prepared_y_test
    if not np.allclose(recomputed, prepared_y_test.cpu().numpy(), rtol=1e-4, atol=1e-5):
        raise RuntimeError(
            "validate.py's recomputed standardization no longer matches prepare.py. "
            "prepare.py's target handling changed; update _decode_context before "
            "trusting any --physical number."
        )

    # Input names, for the band mask. prepare.load_data() does not return them,
    # so read them from the same npz it loaded.
    prefix = f"{prepare.TRACER}_" if prepare.TRACER else ""
    meta = np.load(os.path.join(prepare.DATA_DIR, f"{prefix}test.npz"), allow_pickle=True)
    param_names = [str(v) for v in meta["param_names"]]
    # scale_data.py's factor, if this dataset is a scaled copy. Needed because
    # --select-detect-cap is an ABSOLUTE threshold on true sigma: applied to scaled
    # targets it selects a completely different subset (on config/v6 the scaled
    # median is ~178, so a cap of 100 would drop ~60% of rows instead of ~0.1%),
    # and the sandbox would then be selecting on a different metric than train.py
    # deploys on -- the very mismatch this metric exists to remove.
    scale_expressions = load_scale_expressions(prepare.DATA_DIR)
    # value_score's per-target unit, as in train.py: the interquartile range of
    # the physical training labels.
    y_tr_phys = (unscale_targets(y_tr, scale_expressions, x_tr, param_names, target_names)
                 if scale_expressions else y_tr)
    iqr = np.subtract(*np.percentile(y_tr_phys, [75, 25], axis=0))
    return dict(target_names=target_names, log_normalize=ln, linthresh=linthresh,
                y_mu=y_mu, y_sigma=y_sigma, y_test_true=y_te, x_test_raw=x_te,
                param_names=param_names,
                scale_expressions=scale_expressions,
                y_train_iqr=np.where(iqr > 0, iqr, 1.0))


def _physical_test_targets(model, ctx):
    """`(y_pred, y_true)` on the test split, both in physical units."""
    from prepare import x_test as prepared_x_test
    model.eval()
    with torch.no_grad():
        pred_n = model(prepared_x_test).cpu().numpy()
    y_pred = transform_emulator_targets_inverse(
        pred_n * ctx["y_sigma"] + ctx["y_mu"], ctx["target_names"],
        log_normalize=ctx["log_normalize"], y_linthresh=ctx["linthresh"],
        sigma_floor=None)
    y_true = ctx["y_test_true"]
    # Physical units on BOTH sides before the cap, exactly as train.py does. The
    # log-ratio itself is scale-invariant, so this changes only WHICH rows are
    # selected -- but that is the whole point of the cap.
    if ctx["scale_expressions"]:
        y_pred = unscale_targets(y_pred, ctx["scale_expressions"], ctx["x_test_raw"],
                                 ctx["param_names"], ctx["target_names"])
        y_true = unscale_targets(y_true, ctx["scale_expressions"], ctx["x_test_raw"],
                                 ctx["param_names"], ctx["target_names"])
    return y_pred, y_true


def cov_score(model, ctx, detect_cap):
    """Median covariance error over the rows whose every true sigma is below the cap.

    Mirrors the cov score in ``train.py:_physical_scores``, the metric production
    selects its DEPLOYED checkpoint on by default: ``util.emulator_covariance_error``,
    the sigma and rho targets scored together as one matrix, as a log10 ratio. Returns
    None when the targets are not a sigma/rho covariance, so the caller can fall back
    to ``sigma_score`` as train.py does.
    """
    names = ctx["target_names"]
    if covariance_layout(names) is None:
        return None
    y_pred, y_true = _physical_test_targets(model, ctx)
    idx = [j for j, t in enumerate(names) if t.startswith("sigma")]
    rows = (y_true[:, idx] < detect_cap).all(axis=1)
    err = emulator_covariance_error(y_pred[rows], y_true[rows], names)
    err = err[~np.isnan(err)]
    return float(np.median(err)) if err.size else None


def sigma_score(model, ctx, detect_cap):
    """Median |log10(pred/true)| over sigma targets on the detectable subset.

    Mirrors the sigma score in ``train.py:_physical_scores`` (``--select-metric
    sigma``); blind to rho. Returns None when there are no sigma targets, so the
    caller can fall back to ``value_score`` as train.py does.

    This exists because the two used to disagree. Selecting here on the
    standardized ``test_mse`` while train.py deployed on ``sigma`` made this
    harness rank architectures in the WRONG ORDER on tail-heavy datasets: on the
    windowed Fourier set the test_mse of a 24/6/4 net bottoms out near epoch 1000
    (the low-Om non-detection tail dominates the standardized variance) while its
    physical bulk error keeps falling to ~9966, so the ladder scored the best
    architecture as the worst and a 6/4/4 net was promoted that production beats
    by 3-6x. See bao/model_config.yaml:dr1_base_fourier.
    """
    idx = [j for j, t in enumerate(ctx["target_names"]) if t.startswith("sigma")]
    if not idx:
        return None
    y_pred, y_true = _physical_test_targets(model, ctx)
    per_target = []
    for j in idx:
        yt = y_true[:, j]
        mask = yt < detect_cap
        if not mask.any():
            continue
        per_target.append(float(np.median(np.abs(
            np.log10(np.clip(y_pred[mask, j], 1e-12, None))
            - np.log10(np.clip(yt[mask], 1e-12, None))))))
    return float(np.mean(per_target)) if per_target else None


def value_score(model, ctx, detect_cap=None):
    """Mean over targets of the median |pred - true| / IQR(train), physical units.

    Mirrors ``train.py:_value_score`` (``--select-metric value``), the metric train.py
    selects on where there are no sigma targets (the ShapeFit mean). Every test row
    counts; the median keeps the extreme-label rows from setting it, as they set the
    test MSE. ``detect_cap`` is unused, for the same call shape as the other scores.
    """
    y_pred, y_true = _physical_test_targets(model, ctx)
    return float(np.mean(np.median(np.abs(y_pred - y_true), axis=0) / ctx["y_train_iqr"]))


def physical_report(model, ctx, band):
    """Per-target physical-unit error for `model`, full box and within `band`."""
    from prepare import x_test as prepared_x_test  # already standardized, on device
    model.eval()
    with torch.no_grad():
        pred_n = model(prepared_x_test).cpu().numpy()
    y_pred = transform_emulator_targets_inverse(
        pred_n * ctx["y_sigma"] + ctx["y_mu"], ctx["target_names"],
        log_normalize=ctx["log_normalize"], y_linthresh=ctx["linthresh"],
        sigma_floor=None)
    y_true = ctx["y_test_true"]
    full = emulator_error_summary(y_pred, y_true, ctx["target_names"])
    in_band = None
    m = band_mask(ctx["x_test_raw"], ctx["param_names"], band)
    if m is not None and m.any():
        in_band = emulator_error_summary(y_pred[m], y_true[m], ctx["target_names"])
    return full, in_band

# --- faithful production schedule (matches train.py: scheduler_type=lambda) ---
# Fallbacks only: `main` overrides them from the analysis's model_config.yaml
# block, then from any explicit flag. These equal bao's blocks.
SCHED_EPOCHS  = TOTAL_EPOCHS   # 10000
N_RESTARTS    = 10
GAMMA         = 0.85
LR            = 1e-3
WEIGHT_DECAY  = 1e-5
WARMUP_FRAC   = 0.05
FINAL_LR_FRAC = 0.01
GRAD_CLIP     = 1.0
BATCH         = 256
EVAL_EVERY    = None       # None = every 1% of the schedule (see main)
SELECT_METRIC = "cov"      # matches train.py's --select-metric default
DETECT_CAP    = 100.0      # matches train.py's --select-detect-cap default

dev = x_train.device


def lr_mult(epoch):
    p = epoch / SCHED_EPOCHS
    if p < WARMUP_FRAC:
        return p / WARMUP_FRAC
    pw = (p - WARMUP_FRAC) / (1 - WARMUP_FRAC)
    c = min(int(pw * N_RESTARTS), N_RESTARTS - 1)
    cp = (pw * N_RESTARTS) % 1.0
    return GAMMA ** c * (FINAL_LR_FRAC + 0.5 * (1 - FINAL_LR_FRAC) * (1 + math.cos(math.pi * cp)))


def make_opt(model):
    try:
        return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    except Exception:
        return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)


def parse_config(tok):
    """`width=24,n_blocks=6,expand=4` -> {"width": 24, "n_blocks": 6, "expand": 4}.

    Named rather than positional, so a token can set whatever kwargs the chosen
    class takes -- including ones the driver has never heard of. Each value is an
    int, else a float, else true/false, else left as a string.
    """
    kw = {}
    for part in tok.split(","):
        key, sep, val = part.partition("=")
        if not sep or not key:
            raise SystemExit(f"config {tok!r}: expected key=value pairs, e.g. "
                             f"width=24,n_blocks=6,expand=4 (seeds go in --seeds)")
        if key in kw:
            raise SystemExit(f"config {tok!r}: {key!r} given twice")
        for cast in (int, float):
            try:
                kw[key] = cast(val)
                break
            except ValueError:
                pass
        else:
            kw[key] = {"true": True, "false": False}.get(val.lower(), val)
    return kw


def resolve_arch(name):
    """The nn.Module subclass called `name` in model.py."""
    cls = getattr(arch_module, name, None)
    if not (isinstance(cls, type) and issubclass(cls, nn.Module)):
        have = sorted(k for k, v in vars(arch_module).items()
                      if isinstance(v, type) and issubclass(v, nn.Module)
                      and v.__module__ == arch_module.__name__ and not k.startswith("_"))
        raise SystemExit(f"--arch {name!r}: no such model class in model.py; have {have}")
    return cls


def complete_configs(arch, configs):
    """Each config with the class's defaults filled in, built once untrained.

    Filling defaults means a run records every kwarg it trained with -- so a ladder
    grouped by `expand` still finds a run whose token left expand at its default.
    Building each config now means a kwarg the class does not take fails at startup,
    not hours in, after the configs ahead of it have trained.
    """
    cls = resolve_arch(arch)
    defaults = {n: p.default for n, p in inspect.signature(cls).parameters.items()
                if p.default is not inspect.Parameter.empty}
    out = []
    for kw in configs:
        try:
            cls(IN_DIM, OUT_DIM, **kw)
        except TypeError as e:
            raise SystemExit(f"{model_label(arch, kw)}: {e}")
        out.append({**kw, **{n: v for n, v in defaults.items() if n not in kw}})
    return out


def run_params(args, label, n_params, seed, band):
    """What validate.py logs about a run, besides the model's own kwargs."""
    return {
        "analysis": args.analysis, "architecture": args.arch,
        "model": label, "params": n_params, "seed": seed,
        "epochs": SCHED_EPOCHS, "select_metric": SELECT_METRIC,
        "detect_cap": DETECT_CAP, "tracer": prepare.TRACER or "",
        "log_normalize": bool(prepare.LOG_NORMALIZE),
        "data_dir": os.path.basename(os.path.normpath(prepare.DATA_DIR)),
        "nn_model": args.nn_model or "", "band": band_label(band),
    }


def run(arch, kw, seed, keep_best=False, ctx=None):
    """Train one config on the faithful schedule; return its best checkpoint.

    Selection follows SELECT_METRIC ('cov' by default, matching train.py). The
    standardized test MSE is always reported alongside, so a run remains
    comparable with the historical tables that were selected on it -- those
    tables are NOT directly comparable to a 'cov'- or 'sigma'-selected best, since
    the metrics can pick different epochs and different winners.
    """
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    model = resolve_arch(arch)(IN_DIM, OUT_DIM, **kw).to(dev)
    label = model_label(arch, kw)
    n_params = sum(p.numel() for p in model.parameters())
    opt = make_opt(model); loss_fn = nn.MSELoss()
    best = float("inf"); best_mse = float("nan"); best_epoch = 0
    best_state = None; t0 = time.time()
    for epoch in range(1, SCHED_EPOCHS + 1):
        model.train()
        m = LR * lr_mult(epoch)
        for g in opt.param_groups: g["lr"] = m
        perm = torch.randperm(N_TRAIN, device=dev)
        for st in range(0, N_TRAIN, BATCH):
            idx = perm[st:st + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        if epoch % EVAL_EVERY == 0:
            mse = evaluate_test_mse(model)
            cur = mse
            if SELECT_METRIC in ("cov", "sigma", "value"):
                score = {"cov": cov_score, "sigma": sigma_score,
                         "value": value_score}[SELECT_METRIC]
                p = score(model, ctx, DETECT_CAP) if ctx is not None else None
                if p is not None:                    # None = nothing to score;
                    cur = p                          # fall back to mse, as train.py does
            if cur < best:
                best, best_mse, best_epoch = cur, mse, epoch
                if keep_best:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  [{label} s{seed}] epoch {epoch}: {cur:.3e} "
                  f"(best {best:.3e}, mse {mse:.3e}) | {time.time()-t0:.0f}s", flush=True)
    if keep_best and best_state is not None:
        model.load_state_dict(best_state)
    return best, best_mse, best_epoch, n_params, time.time() - t0, model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--restarts", type=int, default=None)
    ap.add_argument("--gamma", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=None,
                    help="Evaluate every N epochs. Default: 1%% of --epochs. The old "
                         "fixed 500 sampled each 1000-epoch restart cycle twice and "
                         "missed its end, where the minimum is.")
    ap.add_argument("--nn-model", default=None,
                    help="Block of <analysis>/model_config.yaml whose schedule (lr, "
                         "lr_restarts, lr_gamma, weight_decay, batch_size, "
                         "warmup_fraction, final_lr_frac, grad_clip) this mirrors. "
                         "Default 'default' where it exists (shapefit); otherwise the "
                         "built-in constants (bao). Explicit flags override it.")
    ap.add_argument("--epochs", type=int, default=SCHED_EPOCHS,
                    help="total epochs; the warmup and restart cycles STRETCH with it, "
                         "so doubling it is a slower schedule, not the same run "
                         "continued. "
                         "Default is prepare.TOTAL_EPOCHS (production). Scale it to hold "
                         "optimizer STEPS fixed across train-set sizes, e.g. 8k rows x "
                         "50000 epochs = 40k rows x 10000 epochs at the same batch.")
    ap.add_argument("--physical", action="store_true",
                    help="also report per-target error in PHYSICAL units (relative for "
                         "sigma_*, absolute for rho_*). Required by program.md for any "
                         "cross-arm (raw vs symlog) comparison, since the standardized "
                         "test_mse is not comparable between target spaces.")
    ap.add_argument("--band", action="append", default=None, metavar="PARAM:LO,HI",
                    help="Region of interest for the secondary --physical columns, in "
                         "the analysis's own inputs; repeatable, a row must be inside "
                         "every range. Default util.DEFAULT_BANDS for the analysis "
                         "(bao Om:0.25,0.45; shapefit omega_cdm:0.1,0.2 and "
                         "h:0.6,0.8). 'none' disables.")
    ap.add_argument("--select-metric", choices=("cov", "sigma", "value", "test_mse", "phys"),
                    default="cov",
                    help="Metric used to pick each run's best checkpoint. Default "
                         "'cov' MATCHES train.py, so the ladder ranks architectures the "
                         "way production will deploy them; it falls back to 'sigma' "
                         "where the targets are not a sigma/rho covariance, as train.py "
                         "does, and from 'sigma' to 'value' where there are no sigma "
                         "targets. 'sigma' scores the sigma targets alone ('phys' is an "
                         "alias); 'value' the median |pred - true| / IQR(train) of value "
                         "targets (the ShapeFit mean). 'test_mse' reproduces the pre-2026-09-16 behaviour and "
                         "is kept only for reproducing historical tables -- it mis-ranks "
                         "on tail-heavy datasets (see sigma_score's docstring).")
    ap.add_argument("--select-detect-cap", type=float, default=100.0,
                    help="Upper cap on true sigma for the 'cov' and 'sigma' metrics; rows above "
                         "it are the unlearnable non-detection tail. Matches "
                         "train.py --select-detect-cap.")
    ap.add_argument("--analysis", default=None, choices=("bao", "shapefit"),
                    help="Analysis: picks the model_config.yaml, the default band and "
                         "the MLflow store. Default: inferred from EMULATOR_DATA_DIR "
                         "(.../<analysis>/training_data/...), else bao.")
    ap.add_argument("--mlflow-exp", default=None,
                    help="Log each run to this MLflow experiment, alongside the "
                         "production train.py runs. Off by default so ad-hoc probing "
                         "does not litter the tracking store; set it for any sweep "
                         "whose numbers might be quoted later.")
    ap.add_argument("--arch", default="ResNetRegressor",
                    help="Model class in model.py that the config tokens build.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0],
                    help="Seeds to run each config at (every config x every seed).")
    ap.add_argument("configs", nargs="+", metavar="KEY=VALUE[,KEY=VALUE...]",
                    help="Constructor kwargs for --arch, e.g. width=24,n_blocks=6,expand=4.")
    args = ap.parse_args()
    if args.analysis is None:
        _parts = os.path.normpath(os.path.abspath(prepare.DATA_DIR)).split(os.sep)
        args.analysis = next((a for a in ("shapefit", "bao") if a in _parts), "bao")
    # The schedule production trains with: the analysis's model_config.yaml block,
    # then any explicit flag. lr_mult()/run() read these module globals.
    import yaml
    import tracer_forecast_emulator as _tfe
    _cfg_path = os.path.join(os.path.dirname(os.path.abspath(_tfe.__file__)),
                             args.analysis, "model_config.yaml")
    with open(_cfg_path) as _fh:
        _blocks = yaml.safe_load(_fh) or {}
    if args.nn_model is None and "default" in _blocks:
        args.nn_model = "default"
    if args.nn_model is not None and args.nn_model not in _blocks:
        raise SystemExit(f"--nn-model {args.nn_model!r} not in {_cfg_path}; "
                         f"have {sorted(_blocks)}")
    _blk = _blocks.get(args.nn_model, {}) if args.nn_model else {}
    if _blk.get("scheduler_type", "lambda") != "lambda":
        raise SystemExit(f"{args.nn_model}: scheduler_type {_blk['scheduler_type']!r}; "
                         "this driver only mirrors 'lambda'")

    def _pick(flag, key, fallback):
        return flag if flag is not None else _blk.get(key, fallback)
    LR = float(_pick(args.lr, "lr", LR))
    N_RESTARTS = int(_pick(args.restarts, "lr_restarts", N_RESTARTS))
    GAMMA = float(_pick(args.gamma, "lr_gamma", GAMMA))
    WEIGHT_DECAY = float(_pick(args.weight_decay, "weight_decay", WEIGHT_DECAY))
    BATCH = int(_pick(args.batch, "batch_size", BATCH))
    WARMUP_FRAC = float(_blk.get("warmup_fraction", WARMUP_FRAC))
    FINAL_LR_FRAC = float(_blk.get("final_lr_frac", FINAL_LR_FRAC))
    GRAD_CLIP = float(_blk.get("grad_clip", GRAD_CLIP))
    SCHED_EPOCHS = args.epochs
    EVAL_EVERY = args.eval_every or max(1, SCHED_EPOCHS // 100)
    print(f"[config] analysis={args.analysis} schedule from "
          + (f"{args.analysis}/model_config.yaml:{args.nn_model}" if _blk
             else "built-in constants"), flush=True)
    if "log_normalize" in _blk and bool(_blk["log_normalize"]) != bool(prepare.LOG_NORMALIZE):
        print(f"[config] NOTE: {args.nn_model} sets log_normalize={_blk['log_normalize']} "
              f"but EMULATOR_LOG_NORMALIZE={int(prepare.LOG_NORMALIZE)}; this run is "
              "the OTHER target-space arm from production's.", flush=True)
    SELECT_METRIC = "sigma" if args.select_metric == "phys" else args.select_metric
    DETECT_CAP = args.select_detect_cap
    print(f"[schedule] epochs={SCHED_EPOCHS} lr={LR} restarts={N_RESTARTS} gamma={GAMMA} "
          f"wd={WEIGHT_DECAY} batch={BATCH} warmup={WARMUP_FRAC} final_lr={FINAL_LR_FRAC} "
          f"clip={GRAD_CLIP} eval_every={EVAL_EVERY}", flush=True)
    print(f"[select] metric={SELECT_METRIC}"
          + (f" detect_cap={DETECT_CAP}" if SELECT_METRIC in ("cov", "sigma") else "")
          + ({"cov": "  (matches train.py)", "sigma": "  (train.py --select-metric sigma)"}
             .get(SELECT_METRIC,
                  "  (LEGACY -- mis-ranks on tail-heavy data; historical tables only)")),
          flush=True)
    # 'cov' and 'sigma' selection need the decode context even without --physical reporting.
    _ctx = (_decode_context()
            if (args.physical or SELECT_METRIC in ("cov", "sigma", "value")) else None)
    _band = []
    if args.physical:
        _band = parse_band(args.band if args.band is not None
                           else DEFAULT_BANDS.get(args.analysis))
        band_mask(_ctx["x_test_raw"], _ctx["param_names"], _band)   # fail now, not after training
        print(f"[physical] target space: sigma_ "
              f"{'symlog' if _ctx['log_normalize'] else 'raw'}; band {band_label(_band)}",
              flush=True)
    # train.py falls back the same way; name the metric actually used, so the tsv
    # and MLflow do not mislabel it.
    if SELECT_METRIC == "cov" and _ctx is not None and covariance_layout(
            _ctx["target_names"]) is None:
        SELECT_METRIC = "sigma"
        print("[select] NOTE: targets are not a sigma/rho covariance, so 'cov' is "
              "undefined here; selecting on sigma, as train.py does.", flush=True)
    if SELECT_METRIC == "sigma" and _ctx is not None and not any(
            t.startswith("sigma") for t in _ctx["target_names"]):
        SELECT_METRIC = "value"
        print("[select] NOTE: no sigma_ targets, so 'sigma' is undefined here; "
              "selecting on value, as train.py does.", flush=True)

    # Everything that can reject a config does so before any training.
    configs = [parse_config(tok) for tok in args.configs]
    if args.mlflow_exp:
        # Model kwargs are logged flat under their own names, so a ladder can
        # group by any of them; one that shadows a driver param would silently
        # overwrite it.
        reserved = set(run_params(args, "", 0, 0, None))
        clash = sorted({k for kw in configs for k in kw} & reserved)
        if clash:
            raise SystemExit(f"model kwarg(s) {clash} collide with params "
                             "validate.py logs; rename them in model.py")
    configs = complete_configs(args.arch, configs)
    header = "model\tseed\tparams\tbest_score\tmetric\ttest_mse\tbest_epoch\tseconds\n"
    if os.path.exists(args.out):
        with open(args.out) as fh:
            if fh.readline() != header:
                raise SystemExit(f"{args.out} has a different column layout; "
                                 "write to a new file rather than mix the two")
    new = not os.path.exists(args.out)
    f = open(args.out, "a")
    if new:
        f.write(header); f.flush()
    _prov = _git_provenance()
    _mlf = None
    if args.mlflow_exp:
        import mlflow as _mlf
        _mlf.set_tracking_uri(mlflow_tracking_uri(args.analysis))
        _mlf.set_experiment(args.mlflow_exp)
        print(f"[mlflow] {args.mlflow_exp} @ {mlflow_tracking_uri(args.analysis)}", flush=True)

    for kw, seed in ((kw, seed) for kw in configs for seed in args.seeds):
        label = model_label(args.arch, kw)
        best, best_mse, be, n_params, secs, model = run(
            args.arch, kw, seed, keep_best=args.physical, ctx=_ctx)
        f.write(f"{label}\t{seed}\t{n_params}\t{best:.6e}\t"
                f"{SELECT_METRIC}\t{best_mse:.6e}\t{be}\t{secs:.1f}\n"); f.flush()
        print(f"DONE [{label} s{seed}] params={n_params} best={best:.3e}@{be} "
              f"({SELECT_METRIC}; mse {best_mse:.3e}) {secs:.0f}s", flush=True)

        full = band = None
        if args.physical:
            full, band = physical_report(model, _ctx, _band)
            for name, st in full.items():
                # Relative error for sigma_*, absolute for everything else.
                fmt = ((lambda v: f"{v:8.3%}") if name.startswith("sigma")
                       else (lambda v: f"{v:8.2e}"))
                line = (f"    {name:20s} p50 {fmt(st['p50'])}  p90 {fmt(st['p90'])}"
                        f"  max {fmt(st['max'])}")
                if band is not None:
                    b = band[name]
                    line += f"  | band: p50 {fmt(b['p50'])}  p90 {fmt(b['p90'])}  (n={b['n']})"
                print(line, flush=True)

        if _mlf is not None:
            with _mlf.start_run(run_name=f"{label} s{seed}") as r:
                _mlf.set_tags({**_prov, "driver": "autoresearch/validate.py"})
                _mlf.log_params({**run_params(args, label, n_params, seed, _band), **kw})
                _mlf.log_metrics({"best_score": float(best), "best_mse": float(best_mse),
                                  "best_epoch": int(be), "seconds": float(secs)})
                for name, st in (full or {}).items():
                    _mlf.log_metrics({f"{name}_p50": st["p50"], f"{name}_p90": st["p90"],
                                      f"{name}_max": st["max"]})
                for name, st in (band or {}).items():
                    _mlf.log_metrics({f"{name}_band_p50": st["p50"],
                                      f"{name}_band_p90": st["p90"]})
    f.close()
