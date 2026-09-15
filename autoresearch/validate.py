"""
Faithful validation driver: full production schedule (10000 epochs, 10 cosine
warm restarts, gamma=0.85, warmup 0.05, batch 256, AdamW wd 1e-5, grad clip 1.0)
mirroring the production train.py schedule. Fast index-perm loop + fused AdamW are
math-neutral. Runs the FULL schedule (no early stop) and records best test_mse
per (config, seed) for a clean seed-sweep comparison.

This is the AUTHORITATIVE architecture-comparison harness; screen.py is only a
fast pre-filter (it mis-ranks here, see experiments.md). Outputs go to the
gitignored dev/ directory.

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
    emulator_error_summary,
    transform_emulator_targets_forward,
    transform_emulator_targets_inverse,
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

    # Om column, for the band mask. prepare.load_data() does not return param
    # names, so read them from the same npz it loaded.
    prefix = f"{prepare.TRACER}_" if prepare.TRACER else ""
    meta = np.load(os.path.join(prepare.DATA_DIR, f"{prefix}test.npz"), allow_pickle=True)
    param_names = list(meta["param_names"])
    om_col = param_names.index("Om") if "Om" in param_names else None
    return dict(target_names=target_names, log_normalize=ln, linthresh=linthresh,
                y_mu=y_mu, y_sigma=y_sigma, y_test_true=y_te, x_test_raw=x_te,
                om_col=om_col)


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


def run(dim, blocks, expand, seed, keep_best=False):
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    model = ResNetRegressor(IN_DIM, OUT_DIM, hidden_dim=dim, n_hidden=blocks, expand=expand).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = make_opt(model); loss_fn = nn.MSELoss()
    best = float("inf"); best_epoch = 0; best_state = None; t0 = time.time()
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
            cur = evaluate_test_mse(model)
            if cur < best:
                best, best_epoch = cur, epoch
                if keep_best:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"  [{dim}/{blocks}/{expand} s{seed}] epoch {epoch}: {cur:.3e} (best {best:.3e}) "
                  f"| {time.time()-t0:.0f}s", flush=True)
    if keep_best and best_state is not None:
        model.load_state_dict(best_state)
    return best, best_epoch, n_params, time.time() - t0, model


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
                    help="LO,HI Om band for the secondary --physical columns "
                         "(default the DESI-relevant range); 'none' to disable.")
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
    print(f"[schedule] epochs={SCHED_EPOCHS} lr={LR} restarts={N_RESTARTS} gamma={GAMMA} "
          f"wd={WEIGHT_DECAY} batch={BATCH} eval_every={EVAL_EVERY}", flush=True)
    _ctx = _decode_context() if args.physical else None
    _om_band = None
    if args.physical and args.om_band.lower() != "none":
        _om_band = tuple(float(v) for v in args.om_band.split(","))
    if args.physical:
        print(f"[physical] target space: sigma_ "
              f"{'symlog' if _ctx['log_normalize'] else 'raw'}; Om band {_om_band}", flush=True)

    new = not os.path.exists(args.out)
    f = open(args.out, "a")
    if new:
        f.write("dim\tblocks\texpand\tseed\tparams\tbest_mse\tbest_epoch\tseconds\n"); f.flush()
    for tok in args.configs:
        dim, blocks, expand, seed = (int(v) for v in tok.split(","))
        best, be, n_params, secs, model = run(dim, blocks, expand, seed, keep_best=args.physical)
        f.write(f"{dim}\t{blocks}\t{expand}\t{seed}\t{n_params}\t{best:.6e}\t{be}\t{secs:.1f}\n"); f.flush()
        print(f"DONE [{tok}] params={n_params} best={best:.3e}@{be} {secs:.0f}s", flush=True)
        if args.physical:
            full, band = physical_report(model, _ctx, _om_band)
            for name, st in full.items():
                line = (f"    {name:20s} p50 {st['p50']:8.3%}  p90 {st['p90']:8.3%}"
                        f"  max {st['max']:10.2%}")
                if band is not None:
                    b = band[name]
                    line += f"  | Om band: p50 {b['p50']:8.3%}  p90 {b['p90']:8.3%}  (n={b['n']})"
                print(line, flush=True)
    f.close()
