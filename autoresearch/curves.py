"""
Read validate.py logs back as learning curves and decide whether each run PLATEAUED.

validate.py prints `epoch N: <score> (best ..., mse ...)` every --eval-every epochs
and a per-target --physical report after DONE. This tabulates, per log:

  best       best selection score (phys = median |log10(pred/true)| over sigma_*)
  @frac      best epoch as a fraction of the schedule
  cyc        best score within each LR restart cycle (the running min per cycle
             shows whether the score is still falling across the last restarts)
  late_gain  (min over cycles 0..n-3) / (min over the last two cycles) - 1: how
             much the last two restarts improved on everything before them
  flag       UNCONVERGED if the best epoch is in the last 10% of the schedule
             AND the last two cycles still improved by more than --tol

and, from the --physical block, the sigma_* p50/p90 full-box and in the band.

Usage (from autoresearch/):
    python curves.py dev/logs/lad_*.log
    python curves.py --group dev/logs/lad_*.log   # mean +- spread over seeds
"""
import argparse, collections, re, sys
import numpy as np

EPOCH_RE = re.compile(r"\] epoch (\d+): ([0-9.eE+-]+) \(best")
SCHED_RE = re.compile(r"\[schedule\] epochs=(\d+) lr=\S+ restarts=(\d+)")
PHYS_RE = re.compile(r"^\s+(sigma_\S+|rho_\S+)\s+p50\s+([0-9.]+)%\s+p90\s+([0-9.]+)%"
                     r"(?:.*Om band: p50\s+([0-9.]+)%\s+p90\s+([0-9.]+)%)?")
WARMUP = 0.05


def parse(path):
    ep, sc = [], []
    epochs = restarts = None
    phys = {}
    with open(path) as fh:
        for line in fh:
            m = SCHED_RE.search(line)
            if m:
                epochs, restarts = int(m.group(1)), int(m.group(2))
            m = EPOCH_RE.search(line)
            if m:
                ep.append(int(m.group(1))); sc.append(float(m.group(2)))
            m = PHYS_RE.match(line)
            if m:
                phys[m.group(1)] = tuple(float(v) if v else np.nan for v in m.groups()[1:])
    return dict(epochs=epochs, restarts=restarts, ep=np.array(ep), sc=np.array(sc), phys=phys)


def analyse(r, tol):
    ep, sc, E, R = r["ep"], r["sc"], r["epochs"], r["restarts"]
    if not len(ep):
        return None
    ib = int(np.argmin(sc))
    frac = ep[ib] / E
    # cycle index of each eval: warmup counts as cycle 0
    pw = np.clip((ep / E - WARMUP) / (1 - WARMUP), 0, 1 - 1e-9)
    cyc = np.minimum((pw * R).astype(int), R - 1)
    cmin = [float(sc[cyc == c].min()) if (cyc == c).any() else np.nan for c in range(R)]
    done = len(ep) and ep[-1] >= E
    before = np.nanmin(cmin[:R - 2]) if R > 2 else np.nan
    last = np.nanmin(cmin[R - 2:])
    gain = before / last - 1 if np.isfinite(before) and np.isfinite(last) else np.nan
    flag = ""
    if not done:
        flag = "RUNNING"
    elif frac > 0.9 and gain > tol:
        flag = "UNCONVERGED"
    return dict(best=float(sc[ib]), frac=frac, best_ep=int(ep[ib]), cmin=cmin,
                gain=gain, flag=flag, done=done, last_ep=int(ep[-1]))


def sig_stats(phys, prefix="sigma_"):
    s = [v for k, v in phys.items() if k.startswith(prefix)]
    if not s:
        return (np.nan,) * 4
    a = np.array(s)
    return tuple(np.nanmean(a[:, i]) for i in range(4))  # p50, p90, band p50, band p90


def key_of(path):
    name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return re.sub(r"_s\d+$", "", name), name


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--group", action="store_true", help="aggregate seeds (name ..._s<N>)")
    ap.add_argument("--tol", type=float, default=0.02,
                    help="late-cycle relative gain above which a late best is 'still falling'")
    ap.add_argument("--cycles", action="store_true", help="print per-cycle minima")
    ap.add_argument("--full", action="store_true",
                    help="with --group: sigma AND rho p50/p90, full box and band (%%; rho abs x100)")
    a = ap.parse_args()
    rows = []
    for p in sorted(a.logs):
        r = parse(p)
        an = analyse(r, a.tol)
        if an is None:
            continue
        g, name = key_of(p)
        rows.append((g, name, r, an, sig_stats(r["phys"]) + sig_stats(r["phys"], "rho_")))
    if not a.group:
        print(f"{'run':44s} {'best':>9s} {'@ep':>6s} {'frac':>5s} {'lategain':>8s} "
              f"{'sig p50':>8s} {'sig p90':>8s} {'band50':>7s} {'band90':>7s} flag")
        for g, name, r, an, st in rows:
            print(f"{name:44s} {an['best']:9.3e} {an['best_ep']:6d} {an['frac']:5.2f} "
                  f"{an['gain']:+8.1%} {st[0]:7.3f}% {st[1]:7.3f}% {st[2]:6.3f}% {st[3]:6.3f}% "
                  f"{an['flag'] or ''}{'' if an['done'] else ' @'+str(an['last_ep'])}")
            if a.cycles:
                print("    cycle minima: " + " ".join(f"{v:.3e}" for v in an["cmin"]))
    elif a.full:
        grp = collections.OrderedDict()
        for g, name, r, an, st in rows:
            grp.setdefault(g, []).append((an, st))
        print(f"{'config':34s} {'n':>2s} {'phys mean':>9s} {'spread':>6s} | sigma % "
              f"{'p50':>6s} {'p90':>6s} {'bp50':>6s} {'bp90':>6s} | rho abs x100 "
              f"{'p50':>6s} {'p90':>6s} {'bp50':>6s} {'bp90':>6s}")
        for g, lst in grp.items():
            b = np.array([x[0]["best"] for x in lst])
            st = np.nanmean(np.array([x[1] for x in lst]), axis=0)
            print(f"{g:34s} {len(b):2d} {b.mean():9.3e} {(b.max()-b.min())/b.mean():6.0%} |         "
                  + " ".join(f"{v:6.3f}" for v in st[:4]) + " |              "
                  + " ".join(f"{v:6.3f}" for v in st[4:]))
    else:
        grp = collections.OrderedDict()
        for g, name, r, an, st in rows:
            grp.setdefault(g, []).append((an, st))
        print(f"{'config':40s} {'n':>2s} {'best mean':>10s} {'min':>9s} {'max':>9s} {'spread%':>7s} "
              f"{'frac(mean)':>10s} {'sig p50':>8s} {'band50':>7s} {'band90':>7s} flags")
        for g, lst in grp.items():
            b = np.array([x[0]["best"] for x in lst])
            fr = np.mean([x[0]["frac"] for x in lst])
            st = np.nanmean(np.array([x[1] for x in lst]), axis=0)
            flags = ",".join(sorted({x[0]["flag"] for x in lst if x[0]["flag"]}))
            print(f"{g:40s} {len(b):2d} {b.mean():10.3e} {b.min():9.3e} {b.max():9.3e} "
                  f"{(b.max()-b.min())/b.mean():7.1%} {fr:10.2f} {st[0]:7.3f}% {st[2]:6.3f}% "
                  f"{st[3]:6.3f}% {flags}")
