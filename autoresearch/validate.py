"""
Faithful validation driver: full production schedule (10000 epochs, 10 cosine
warm restarts, gamma=0.85, warmup 0.05, batch 256, AdamW wd 1e-5, grad clip 1.0)
mirroring the production train.py schedule. Fast index-perm loop + fused AdamW are
math-neutral. Runs the FULL schedule (no early stop) and records each config's best
checkpoint per (config, seed) for a clean seed-sweep comparison.

Selection uses `--select-metric`, default **phys** -- the same metric train.py picks
its DEPLOYED checkpoint with. Until 2026-09-16 this harness selected on standardized
test_mse while production deployed on phys, and on tail-heavy datasets the two rank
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
be outsourced to full production A/B runs. `--om-band LO,HI` restricts the
secondary columns to a cosmology band (default the DESI-relevant 0.25-0.45),
because these emulators train over priors far wider than anyone forecasts in and
the wide-box tail dominates any unmasked statistic.

Usage (from autoresearch/):
    CUDA_VISIBLE_DEVICES=0 python validate.py --out dev/validate.tsv 12,6,4,42
    CUDA_VISIBLE_DEVICES=0 python validate.py --physical --out dev/v.tsv 6,4,4,42
"""
import argparse, math, os, sys, time
import numpy as np
import torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import prepare
from prepare import TOTAL_EPOCHS, IN_DIM, OUT_DIM, N_TRAIN, x_train, y_train, evaluate_test_mse
from model import ResNetRegressor
from util import (
    append_run_records,
    emulator_error_summary,
    git_provenance,
    load_scale_expressions,
    mlflow_tracking_uri,
    run_record_rows,
    transform_emulator_targets_forward,
    transform_emulator_targets_inverse,
    unscale_targets,
)


def _decode_context(band_param="Om"):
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

    # Om column, for the band mask. prepare.load_data() does not return param
    # names, so read them from the same npz it loaded.
    prefix = f"{prepare.TRACER}_" if prepare.TRACER else ""
    meta = np.load(os.path.join(prepare.DATA_DIR, f"{prefix}test.npz"), allow_pickle=True)
    param_names = [str(v) for v in meta["param_names"]]
    om_col = param_names.index(band_param) if band_param in param_names else None
    # scale_data.py's factor, if this dataset is a scaled copy. Needed because
    # --select-detect-cap is an ABSOLUTE threshold on true sigma: applied to scaled
    # targets it selects a completely different subset (on config/v6 the scaled
    # median is ~178, so a cap of 100 would drop ~60% of rows instead of ~0.1%),
    # and the sandbox would then be selecting on a different metric than train.py
    # deploys on -- the very mismatch this metric exists to remove.
    scale_expressions = load_scale_expressions(prepare.DATA_DIR)
    return dict(target_names=target_names, log_normalize=ln, linthresh=linthresh,
                y_mu=y_mu, y_sigma=y_sigma, y_test_true=y_te, x_test_raw=x_te,
                om_col=om_col, param_names=param_names,
                scale_expressions=scale_expressions)


def phys_score(model, ctx, detect_cap):
    """Median |log10(pred/true)| over sigma targets on the detectable subset.

    Mirrors ``train.py:_phys_score`` -- the metric production actually selects its
    DEPLOYED checkpoint on. Returns None when there are no sigma targets, so the
    caller can fall back to the standardized test MSE exactly as train.py does.

    This exists because the two used to disagree. Selecting here on the
    standardized ``test_mse`` while train.py deployed on ``phys`` made this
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


def physical_report(model, ctx, om_band):
    """Per-target physical-unit error for `model`, full box and Om-band."""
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
    band = None
    if ctx["om_col"] is not None and om_band is not None:
        lo, hi = om_band
        m = (ctx["x_test_raw"][:, ctx["om_col"]] >= lo) & (ctx["x_test_raw"][:, ctx["om_col"]] < hi)
        if m.any():
            band = emulator_error_summary(y_pred[m], y_true[m], ctx["target_names"])
    return full, band

# --- faithful production schedule (matches train.py: scheduler_type=lambda) ---
SCHED_EPOCHS  = TOTAL_EPOCHS   # 10000
N_RESTARTS    = 10
GAMMA         = 0.85
LR            = 1e-3
WEIGHT_DECAY  = 1e-5
WARMUP_FRAC   = 0.05
FINAL_LR_FRAC = 0.01
GRAD_CLIP     = 1.0
BATCH         = 256
EVAL_EVERY    = 500
SELECT_METRIC = "phys"     # matches train.py's --select-metric default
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


def run(dim, blocks, expand, seed, keep_best=False, ctx=None):
    """Train one config on the faithful schedule; return its best checkpoint.

    Selection follows SELECT_METRIC ('phys' by default, matching train.py). The
    standardized test MSE is always reported alongside, so a run remains
    comparable with the historical tables that were selected on it -- those
    tables are NOT directly comparable to a 'phys'-selected best, since the two
    metrics can pick different epochs and different winners.
    """
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    model = ResNetRegressor(IN_DIM, OUT_DIM, hidden_dim=dim, n_hidden=blocks, expand=expand).to(dev)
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
            if SELECT_METRIC == "phys":
                p = phys_score(model, ctx, DETECT_CAP) if ctx is not None else None
                if p is not None:                    # None = no sigma targets;
                    cur = p                          # fall back to mse, as train.py does
            if cur < best:
                best, best_mse, best_epoch = cur, mse, epoch
                if keep_best:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  [{dim}/{blocks}/{expand} s{seed}] epoch {epoch}: {cur:.3e} "
                  f"(best {best:.3e}, mse {mse:.3e}) | {time.time()-t0:.0f}s", flush=True)
    if keep_best and best_state is not None:
        model.load_state_dict(best_state)
    return best, best_mse, best_epoch, n_params, time.time() - t0, model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--restarts", type=int, default=N_RESTARTS)
    ap.add_argument("--gamma", type=float, default=GAMMA)
    ap.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--eval-every", type=int, default=EVAL_EVERY)
    ap.add_argument("--epochs", type=int, default=SCHED_EPOCHS,
                    help="total epochs; the warmup and restart cycles stretch with it. "
                         "Default is prepare.TOTAL_EPOCHS (production). Scale it to hold "
                         "optimizer STEPS fixed across train-set sizes, e.g. 8k rows x "
                         "50000 epochs = 40k rows x 10000 epochs at the same batch.")
    ap.add_argument("--physical", action="store_true",
                    help="also report per-target error in PHYSICAL units (relative for "
                         "sigma_*, absolute for rho_*). Required by program.md for any "
                         "cross-arm (raw vs symlog) comparison, since the standardized "
                         "test_mse is not comparable between target spaces.")
    ap.add_argument("--om-band", default="0.25,0.45",
                    help="LO,HI range of --band-param for the secondary --physical "
                         "columns (default the DESI-relevant Om range); 'none' to "
                         "disable.")
    ap.add_argument("--band-param", default="Om",
                    help="Which INPUT the band restricts. 'Om' suits bao; shapefit "
                         "samples omega_cdm/omega_b/h and has no Om column, so pass "
                         "one of its own inputs there.")
    ap.add_argument("--select-metric", choices=("phys", "test_mse"), default="phys",
                    help="Metric used to pick each run's best checkpoint. Default "
                         "'phys' MATCHES train.py, so the ladder ranks architectures "
                         "the way production will deploy them. 'test_mse' reproduces "
                         "the pre-2026-09-16 behaviour and is kept only for "
                         "reproducing historical tables -- it mis-ranks on tail-heavy "
                         "datasets (see phys_score's docstring).")
    ap.add_argument("--select-detect-cap", type=float, default=100.0,
                    help="Upper cap on true sigma for the 'phys' metric; rows above "
                         "it are the unlearnable non-detection tail. Matches "
                         "train.py --select-detect-cap.")
    ap.add_argument("--analysis", default="bao",
                    help="Analysis subtree, for the MLflow tracking URI (bao|shapefit).")
    ap.add_argument("--mlflow-exp", default=None,
                    help="Log each run to this MLflow experiment, alongside the "
                         "production train.py runs. Off by default so ad-hoc probing "
                         "does not litter the tracking store; set it for any sweep "
                         "whose numbers might be quoted later.")
    ap.add_argument("--results", default=None,
                    help="Append one row per (run, target) to this TSV -- the "
                         "branch-durable summary that experiments.md prose should "
                         "refer to instead of hand-transcribed tables. Conventionally "
                         "autoresearch/results.tsv, which IS tracked (unlike dev/).")
    ap.add_argument("configs", nargs="+", help="dim,blocks,expand,seed tokens")
    args = ap.parse_args()
    # Allow schedule search for new configs (base_omegak_w_wa): override the
    # default base-cosmo schedule. lr_mult()/run() read these module globals.
    LR = args.lr
    N_RESTARTS = args.restarts
    GAMMA = args.gamma
    WEIGHT_DECAY = args.weight_decay
    BATCH = args.batch
    EVAL_EVERY = args.eval_every
    SCHED_EPOCHS = args.epochs
    SELECT_METRIC = args.select_metric
    DETECT_CAP = args.select_detect_cap
    print(f"[schedule] epochs={SCHED_EPOCHS} lr={LR} restarts={N_RESTARTS} gamma={GAMMA} "
          f"wd={WEIGHT_DECAY} batch={BATCH} eval_every={EVAL_EVERY}", flush=True)
    print(f"[select] metric={SELECT_METRIC}"
          + (f" detect_cap={DETECT_CAP}" if SELECT_METRIC == "phys" else "")
          + ("  (matches train.py)" if SELECT_METRIC == "phys"
             else "  (LEGACY -- mis-ranks on tail-heavy data; historical tables only)"),
          flush=True)
    # 'phys' selection needs the decode context even without --physical reporting.
    _ctx = (_decode_context(args.band_param)
            if (args.physical or SELECT_METRIC == "phys") else None)
    _om_band = None
    if args.physical and args.om_band.lower() != "none":
        _om_band = tuple(float(v) for v in args.om_band.split(","))
    if args.physical:
        print(f"[physical] target space: sigma_ "
              f"{'symlog' if _ctx['log_normalize'] else 'raw'}; Om band {_om_band}", flush=True)

    new = not os.path.exists(args.out)
    f = open(args.out, "a")
    if new:
        f.write("dim\tblocks\texpand\tseed\tparams\tbest_score\tmetric\ttest_mse\t"
                "best_epoch\tseconds\n"); f.flush()
    _prov = git_provenance()
    _mlf = None
    if args.mlflow_exp:
        import mlflow as _mlf
        _mlf.set_tracking_uri(mlflow_tracking_uri(args.analysis))
        _mlf.set_experiment(args.mlflow_exp)
        print(f"[mlflow] {args.mlflow_exp} @ {mlflow_tracking_uri(args.analysis)}", flush=True)

    for tok in args.configs:
        dim, blocks, expand, seed = (int(v) for v in tok.split(","))
        best, best_mse, be, n_params, secs, model = run(
            dim, blocks, expand, seed, keep_best=args.physical, ctx=_ctx)
        f.write(f"{dim}\t{blocks}\t{expand}\t{seed}\t{n_params}\t{best:.6e}\t"
                f"{SELECT_METRIC}\t{best_mse:.6e}\t{be}\t{secs:.1f}\n"); f.flush()
        print(f"DONE [{tok}] params={n_params} best={best:.3e}@{be} "
              f"({SELECT_METRIC}; mse {best_mse:.3e}) {secs:.0f}s", flush=True)

        full = band = None
        if args.physical:
            full, band = physical_report(model, _ctx, _om_band)
            for name, st in full.items():
                line = (f"    {name:20s} p50 {st['p50']:8.3%}  p90 {st['p90']:8.3%}"
                        f"  max {st['max']:10.2%}")
                if band is not None:
                    b = band[name]
                    line += f"  | Om band: p50 {b['p50']:8.3%}  p90 {b['p90']:8.3%}  (n={b['n']})"
                print(line, flush=True)

        # Run-level fields shared by the MLflow row and the results TSV, so the two
        # cannot drift apart.
        fields = dict(
            source="validate", analysis=args.analysis, quantity="",
            architecture="resnet",
            data_dir=os.path.basename(os.path.normpath(prepare.DATA_DIR)),
            tracer=prepare.TRACER or "", dim=dim, blocks=blocks, expand=expand,
            params=n_params, seed=seed, epochs=SCHED_EPOCHS,
            select_metric=SELECT_METRIC, best_score=f"{best:.6e}",
            best_mse=f"{best_mse:.6e}", best_epoch=be, seconds=f"{secs:.1f}",
            git_commit=_prov["git_commit"], git_dirty=_prov["git_dirty"],
            utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        run_id = ""
        if _mlf is not None:
            with _mlf.start_run(run_name=f"{dim},{blocks},{expand} s{seed}") as r:
                run_id = r.info.run_id
                _mlf.set_tags({**_prov, "driver": "autoresearch/validate.py"})
                _mlf.log_params({k: fields[k] for k in (
                    "analysis", "data_dir", "tracer", "dim", "blocks", "expand",
                    "params", "seed", "epochs", "select_metric")})
                _mlf.log_params({"log_normalize": bool(prepare.LOG_NORMALIZE),
                                 "detect_cap": DETECT_CAP})
                _mlf.log_metrics({"best_score": float(best), "best_mse": float(best_mse),
                                  "best_epoch": int(be), "seconds": float(secs)})
                for name, st in (full or {}).items():
                    _mlf.log_metrics({f"{name}_p50": st["p50"], f"{name}_p90": st["p90"],
                                      f"{name}_max": st["max"]})
                for name, st in (band or {}).items():
                    _mlf.log_metrics({f"{name}_band_p50": st["p50"],
                                      f"{name}_band_p90": st["p90"]})
        if args.results:
            if full is None:
                print("    [results] skipped: needs --physical for the error summary",
                      flush=True)
            else:
                append_run_records(args.results, run_record_rows(
                    full, band, band=_om_band, band_param=args.band_param,
                    run_id=run_id, **fields))
    f.close()
