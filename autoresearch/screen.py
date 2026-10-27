"""
Fast architecture-screening driver (NOT the faithful production run).

Trains each given config on a short compressed schedule
and records its best score, to rank architectures cheaply. The score is the one
production selects on -- 'cov' (validate.cov_score), 'sigma' (validate.sigma_score)
where the targets are not a sigma/rho covariance, or test_mse where there are no
sigma_ targets -- not the standardized test MSE it used before 2026-09-25,
which program.md's rule 1 had already retired from validate.py. Winners get
re-run faithfully via validate.py (full 10000-epoch schedule + seed sweep).

NOTE: a fast pre-filter only. Its compressed schedule cannot reach the late
LR-restart deep minimum, so its ranking is NOT trustworthy for final decisions
on this problem (see experiments.md) -- use validate.py for those. Outputs go
to the gitignored dev/ directory.

Configs are named kwargs for a class in model.py, exactly as validate.py takes
them (`--arch` picks the class), so a screen's tokens can be pasted into a
validate.py run unchanged.

Usage (run from autoresearch/):
    CUDA_VISIBLE_DEVICES=0 python screen.py --out dev/screen_g0.tsv \
        width=16,n_blocks=4,expand=4 width=24,n_blocks=6,expand=4
"""
import argparse, math, os, sys, time
import torch, torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from prepare import IN_DIM, OUT_DIM, N_TRAIN, x_train, y_train, evaluate_test_mse
# One token format for both drivers: validate.py owns the parser.
from validate import (  # noqa: E402
    DETECT_CAP, _decode_context, complete_configs, cov_score, parse_config, resolve_arch,
    sigma_score)
from util import covariance_layout, model_label  # noqa: E402

# --- compressed screening schedule (relative ranking only) ---
SCHED_EPOCHS = 1200
N_RESTARTS   = 1          # single cosine decay over the screen
GAMMA        = 0.85       # unused: gamma only scales restarts after the first
LR           = 1e-3
WEIGHT_DECAY = 1e-5
WARMUP_FRAC  = 0.05
FINAL_LR_FRAC = 0.01
GRAD_CLIP    = 1.0
BATCH        = 256
EVAL_EVERY   = 200

dev = x_train.device


def lr_mult(epoch):
    p = epoch / SCHED_EPOCHS
    if p < WARMUP_FRAC:
        return p / WARMUP_FRAC
    pw = (p - WARMUP_FRAC) / (1 - WARMUP_FRAC)
    c = min(int(pw * N_RESTARTS), N_RESTARTS - 1)
    cp = (pw * N_RESTARTS) % 1.0
    peak = GAMMA ** c
    return peak * (FINAL_LR_FRAC + 0.5 * (1 - FINAL_LR_FRAC) * (1 + math.cos(math.pi * cp)))


def make_opt(model):
    try:
        return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True)
    except Exception:
        return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)


def screen(arch, kw, seed=42, ctx=None, metric="cov"):
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)
    model = resolve_arch(arch)(IN_DIM, OUT_DIM, **kw).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = make_opt(model)
    loss_fn = nn.MSELoss()
    best = float("inf")
    t0 = time.time()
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
            score = {"cov": cov_score, "sigma": sigma_score}.get(metric)
            cur = score(model, ctx, DETECT_CAP) if score and ctx is not None else None
            if cur is None:
                cur = evaluate_test_mse(model)
            if cur < best: best = cur
    return best, n_params, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arch", default="ResNetRegressor",
                    help="Model class in model.py that the config tokens build.")
    ap.add_argument("configs", nargs="+", metavar="KEY=VALUE[,KEY=VALUE...]",
                    help="Constructor kwargs for --arch, e.g. width=24,n_blocks=6,expand=4.")
    args = ap.parse_args()

    # Reject bad configs before any training; record defaults as trained.
    configs = complete_configs(args.arch, [parse_config(tok) for tok in args.configs])
    ctx = _decode_context()
    names = ctx["target_names"]
    metric = ("cov" if covariance_layout(names) is not None
              else "sigma" if any(t.startswith("sigma") for t in names) else "test_mse")
    print(f"[select] metric={metric}", flush=True)
    header = "model\tparams\tbest_score\tmetric\tseconds\tseed\n"
    if os.path.exists(args.out):
        with open(args.out) as fh:
            if fh.readline() != header:
                raise SystemExit(f"{args.out} has a different column layout; "
                                 "write to a new file rather than mix the two")
    new = not os.path.exists(args.out)
    f = open(args.out, "a")
    if new:
        f.write(header); f.flush()
    for kw in configs:
        label = model_label(args.arch, kw)
        best, n_params, secs = screen(args.arch, kw, args.seed, ctx, metric)
        f.write(f"{label}\t{n_params}\t{best:.6e}\t{metric}\t{secs:.1f}\t{args.seed}\n"); f.flush()
        print(f"[{label}] params={n_params:6d}  best {metric}={best:.3e}  {secs:.0f}s", flush=True)
    f.close()
