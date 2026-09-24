"""
validate.py, with the seeds of ONE config trained together in one process.

Why: these nets are launch-bound -- a 32/13/4 net spends its time launching ~200
tiny kernels per step, not computing. Stacking S seeds into batched matmuls
(weights (S, out, in), torch.baddbmm) costs about the same launches as ONE seed,
so an S-seed sweep runs ~S times faster. The per-seed math is unchanged:

  * init: seed s builds its own ResNetRegressor after torch.manual_seed(s), exactly
    as validate.run does, and its weights are copied into slice s;
  * data order: seed s draws its epoch permutations from a CUDA generator seeded
    with s -- the same Philox stream validate.run's torch.cuda.manual_seed(s) gives
    the default generator, so the permutations are identical;
  * loss: sum over seeds of each seed's MSE, so each slice's gradient is its own;
  * AdamW (fused) and weight decay are elementwise, so stacking is exact;
  * grad clipping is PER SEED (norm over that seed's slice of every parameter),
    reproducing torch.nn.utils.clip_grad_norm_'s total_norm + 1e-6 and clamp at 1.

Selection, evaluation, the physical curve and the --jsonl/--out records reuse
validate.py's own functions, and each seed's record is the same shape validate.py
writes, so the two drivers aggregate together. Only ResNetRegressor is supported.

Usage (from autoresearch/):
    CUDA_VISIBLE_DEVICES=1 python seedbatch.py --out dev/x.tsv --jsonl dev/x.jsonl \
        --physical --gamma 0.5 --eval-every 50 --epochs 20000 --seeds 0 1 2 \
        width=32,n_blocks=13,expand=4
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import validate as V
import prepare
from prepare import IN_DIM, OUT_DIM, N_TRAIN, x_train, y_train, evaluate_test_mse
from model import ResNetRegressor
from util import model_label


class StackedResNet(nn.Module):
    """S independent ResNetRegressors as batched parameters."""

    def __init__(self, singles):
        super().__init__()
        S = len(singles)
        st = lambda get: nn.Parameter(torch.stack([get(m).detach().clone() for m in singles]))
        self.S = S
        self.w_in = st(lambda m: m.proj_in.weight); self.b_in = st(lambda m: m.proj_in.bias)
        nb = len(singles[0].blocks)
        self.w1 = nn.ParameterList([st(lambda m, i=i: m.blocks[i].fc1.weight) for i in range(nb)])
        self.b1 = nn.ParameterList([st(lambda m, i=i: m.blocks[i].fc1.bias) for i in range(nb)])
        self.w2 = nn.ParameterList([st(lambda m, i=i: m.blocks[i].fc2.weight) for i in range(nb)])
        self.b2 = nn.ParameterList([st(lambda m, i=i: m.blocks[i].fc2.bias) for i in range(nb)])
        self.w_out = st(lambda m: m.proj_out.weight); self.b_out = st(lambda m: m.proj_out.bias)

    @staticmethod
    def _lin(x, w, b):  # x (S,B,in) w (S,out,in) b (S,out)
        return torch.baddbmm(b.unsqueeze(1), x, w.transpose(1, 2))

    def forward(self, x):
        h = F.silu(self._lin(x, self.w_in, self.b_in))
        for w1, b1, w2, b2 in zip(self.w1, self.b1, self.w2, self.b2):
            h = h + self._lin(F.silu(self._lin(h, w1, b1)), w2, b2)
        return self._lin(h, self.w_out, self.b_out)

    def state_of(self, s):
        """Seed s's weights as a ResNetRegressor state_dict."""
        sd = {"proj_in.weight": self.w_in[s], "proj_in.bias": self.b_in[s],
              "proj_out.weight": self.w_out[s], "proj_out.bias": self.b_out[s]}
        for i in range(len(self.w1)):
            sd[f"blocks.{i}.fc1.weight"] = self.w1[i][s]; sd[f"blocks.{i}.fc1.bias"] = self.b1[i][s]
            sd[f"blocks.{i}.fc2.weight"] = self.w2[i][s]; sd[f"blocks.{i}.fc2.bias"] = self.b2[i][s]
        return {k: v.detach().clone() for k, v in sd.items()}


class FlatGrads:
    """All parameter gradients as contiguous views into ONE flat buffer.

    Each parameter is (S, ...) and contiguous, so its gradient is a contiguous
    chunk of S*n elements, seed-major. Autograd accumulates in place into an
    existing .grad, so the buffer is zeroed once per step (one kernel) instead of
    per parameter, and per-seed clipping becomes a segment sum over the buffer
    (a handful of kernels) instead of three kernels per parameter.
    """

    def __init__(self, params, S):
        n = sum(p.numel() for p in params)
        dev = params[0].device
        self.buf = torch.zeros(n, device=dev)
        seed_of = []
        off = 0
        for p in params:
            k = p.numel()
            p.grad = self.buf[off:off + k].view_as(p)
            seed_of.append(torch.arange(S, device=dev).repeat_interleave(k // S))
            off += k
        self.seed_of = torch.cat(seed_of)
        self.S = S

    def zero_(self):
        self.buf.zero_()

    def clip_(self, max_norm):
        sq = torch.zeros(self.S, device=self.buf.device).index_add_(0, self.seed_of, self.buf * self.buf)
        coef = torch.clamp(max_norm / (sq.sqrt() + 1e-6), max=1.0)
        self.buf.mul_(coef[self.seed_of])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--lr", type=float, default=V.LR)
    ap.add_argument("--restarts", type=int, default=V.N_RESTARTS)
    ap.add_argument("--gamma", type=float, default=V.GAMMA)
    ap.add_argument("--weight-decay", type=float, default=V.WEIGHT_DECAY)
    ap.add_argument("--batch", type=int, default=V.BATCH)
    ap.add_argument("--eval-every", type=int, default=V.EVAL_EVERY)
    ap.add_argument("--epochs", type=int, default=V.SCHED_EPOCHS)
    ap.add_argument("--physical", action="store_true")
    ap.add_argument("--om-band", default="0.25,0.45")
    ap.add_argument("--band-param", default="Om")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--graph", action="store_true",
                    help="capture the full-batch train step as a CUDA graph (math-identical "
                         "up to float rounding; checked against eager in experiments.md)")
    ap.add_argument("config")
    args = ap.parse_args()
    V.LR, V.N_RESTARTS, V.GAMMA = args.lr, args.restarts, args.gamma
    V.WEIGHT_DECAY, V.BATCH, V.EVAL_EVERY, V.SCHED_EPOCHS = (
        args.weight_decay, args.batch, args.eval_every, args.epochs)
    V.SELECT_METRIC = "test_mse"   # 'phys' is undefined without sigma_ targets
    if any(t.startswith("sigma") for t in prepare.TARGET_NAMES):
        raise SystemExit("seedbatch.py selects on test_mse only; use validate.py for sigma_ data")
    print(f"[schedule] epochs={V.SCHED_EPOCHS} lr={V.LR} restarts={V.N_RESTARTS} "
          f"gamma={V.GAMMA} wd={V.WEIGHT_DECAY} batch={V.BATCH} eval_every={V.EVAL_EVERY} "
          f"seeds={args.seeds}", flush=True)
    ctx = V._decode_context(args.band_param)
    om_band = None if args.om_band.lower() == "none" else tuple(float(v) for v in args.om_band.split(","))
    kw = V.complete_configs("ResNetRegressor", [V.parse_config(args.config)])[0]
    label = model_label("ResNetRegressor", kw)
    dev = x_train.device
    S = len(args.seeds)

    singles, gens = [], []
    for seed in args.seeds:
        torch.manual_seed(seed); torch.cuda.manual_seed(seed)
        singles.append(ResNetRegressor(IN_DIM, OUT_DIM, **kw))
        g = torch.Generator(device=dev); g.manual_seed(seed); gens.append(g)
    n_params = sum(p.numel() for p in singles[0].parameters())
    net = StackedResNet(singles).to(dev)
    evals = [ResNetRegressor(IN_DIM, OUT_DIM, **kw).to(dev) for _ in args.seeds]
    params = list(net.parameters())
    if args.graph:
        # CUDA-graph mode: the LR must live on the device so the captured step
        # reads the current value; fused+capturable AdamW supports that.
        lr_t = torch.tensor(V.LR, device=dev)
        opt = torch.optim.AdamW(params, lr=lr_t, weight_decay=V.WEIGHT_DECAY,
                                fused=True, capturable=True)
    else:
        try:
            opt = torch.optim.AdamW(params, lr=V.LR, weight_decay=V.WEIGHT_DECAY, fused=True)
        except Exception:
            opt = torch.optim.AdamW(params, lr=V.LR, weight_decay=V.WEIGHT_DECAY)

    fg = FlatGrads(params, S)

    def train_step(idx):
        fg.zero_()
        pred = net(x_train[idx])                          # (S, B, out)
        # sum of per-seed means == each seed's own nn.MSELoss()
        loss = (pred - y_train[idx]).pow(2).mean(dim=(1, 2)).sum()
        loss.backward()
        fg.clip_(V.GRAD_CLIP)
        opt.step()

    graph = None
    static_idx = torch.zeros((S, V.BATCH), dtype=torch.long, device=dev)
    n_eager_full = 0
    side = torch.cuda.Stream() if args.graph else None
    best = [float("inf")] * S; best_epoch = [0] * S; best_state = [None] * S
    curves = [[] for _ in range(S)]
    t0 = time.time()
    names = ctx["target_names"]
    for epoch in range(1, V.SCHED_EPOCHS + 1):
        net.train()
        m = V.LR * V.lr_mult(epoch)
        if args.graph:
            lr_t.fill_(m)
        else:
            for gr in opt.param_groups: gr["lr"] = m
        perms = torch.stack([torch.randperm(N_TRAIN, device=dev, generator=g) for g in gens])
        for st in range(0, N_TRAIN, V.BATCH):
            idx = perms[:, st:st + V.BATCH]                  # (S, B)
            if not args.graph or idx.shape[1] != V.BATCH:
                train_step(idx)                              # eager (and ragged last batch)
            elif graph is None and n_eager_full < 3:
                # warmup = the schedule's own first real steps, on a side stream
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    train_step(idx)
                torch.cuda.current_stream().wait_stream(side)
                n_eager_full += 1
            else:
                if graph is None:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        train_step(static_idx)
                static_idx.copy_(idx)
                graph.replay()
        if epoch % V.EVAL_EVERY == 0:
            line = []
            for s in range(S):
                ev = evals[s]; ev.load_state_dict(net.state_of(s))
                mse = evaluate_test_mse(ev)
                if mse < best[s]:
                    best[s], best_epoch[s] = mse, epoch
                    best_state[s] = net.state_of(s)
                rec = {"epoch": epoch, "mse": mse, "lr": m}
                if args.physical:
                    full, band = V.physical_report(ev, ctx, om_band)
                    rec["p50"] = [full[n]["p50"] for n in names]
                    rec["p90"] = [full[n]["p90"] for n in names]
                    if band is not None:
                        rec["band_p50"] = [band[n]["p50"] for n in names]
                        rec["band_p90"] = [band[n]["p90"] for n in names]
                curves[s].append(rec)
                line.append(f"s{args.seeds[s]} mse {mse:.3e} (best {best[s]:.3e})"
                            + (f" p50mean {np.mean(rec['p50']):.3e}" if args.physical else ""))
            print(f"  [{label}] epoch {epoch}: " + " | ".join(line)
                  + f" | {time.time()-t0:.0f}s", flush=True)
    secs = time.time() - t0

    header = "model\tseed\tparams\tbest_score\tmetric\ttest_mse\tbest_epoch\tseconds\n"
    new = not os.path.exists(args.out)
    with open(args.out, "a") as f, open(args.jsonl, "a") as jf:
        if new:
            f.write(header)
        for s, seed in enumerate(args.seeds):
            ev = evals[s]; ev.load_state_dict(best_state[s])
            full = band = None
            if args.physical:
                full, band = V.physical_report(ev, ctx, om_band)
            f.write(f"{label}\t{seed}\t{n_params}\t{best[s]:.6e}\ttest_mse\t{best[s]:.6e}\t"
                    f"{best_epoch[s]}\t{secs:.1f}\n")
            print(f"DONE [{label} s{seed}] params={n_params} best={best[s]:.3e}@{best_epoch[s]} "
                  f"(test_mse) {secs:.0f}s", flush=True)
            for name, stt in (full or {}).items():
                print(f"    {name:10s} p50 {stt['p50']:.3e}  p90 {stt['p90']:.3e}  max {stt['max']:.3e}"
                      + ("" if band is None else f"  | band p50 {band[name]['p50']:.3e}"
                         f"  p90 {band[name]['p90']:.3e} (n={band[name]['n']})"), flush=True)
            rec = {"model": label, "kw": kw, "seed": seed, "params": n_params,
                   "epochs": V.SCHED_EPOCHS, "gamma": V.GAMMA, "restarts": V.N_RESTARTS,
                   "lr": V.LR, "batch": V.BATCH, "eval_every": V.EVAL_EVERY,
                   "tracer": prepare.TRACER, "log_normalize": bool(prepare.LOG_NORMALIZE),
                   "data_dir": prepare.DATA_DIR, "select_metric": "test_mse",
                   "best_score": best[s], "best_mse": best[s], "best_epoch": best_epoch[s],
                   "seconds": secs, "targets": names, "driver": "seedbatch.py",
                   "sel_full": full, "sel_band": band, "curve": curves[s]}
            jf.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
