"""
Score production train.py checkpoints with the SAME physical statistics validate.py
reports, on the checkpoint's own held-out test split (program.md rule 3).

For each model_best.pt: phys (train.py's selection metric: mean over sigma_* of the
median |log10(pred/true)| on rows with true sigma < cap), and the sigma_* p50/p90
relative error full-box and in an Om band (Om derived as (omega_cdm+omega_b)/h^2
when there is no Om column -- no neutrino term).

Usage (repo root on sys.path; from autoresearch/):
    python score_ckpt.py <run_dir_or_ckpt> [...]
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util import (decode_and_unscale, emulator_error_summary, load_model,
                  unscale_targets)  # noqa: E402


def score(path, tracer, cap, band):
    if os.path.isdir(path):
        path = os.path.join(path, "artifacts", "checkpoints", "model_best.pt")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = load_model(ck)
    # train.py records data_path but not the tracer; the split is {TRACER}_test.npz.
    pn = ck["param_names"]; tn = ck["target_names"]
    d = np.load(os.path.join(ck["data_path"], f"{tracer}_test.npz"), allow_pickle=True)
    x = d["x"].astype(np.float32); y = d["y"].astype(np.float64)
    good = np.isfinite(x).all(1) & np.isfinite(y).all(1)
    x, y = x[good], y[good]
    xn = (x - ck["x_mu"].numpy()) / ck["x_sigma"].numpy()
    with torch.no_grad():
        yn = model(torch.from_numpy(xn.astype(np.float32))).numpy()
    lt = ck["y_linthresh"].numpy() if ck.get("y_linthresh") is not None else None
    se = ck.get("scale_expressions") or ()
    yhat = decode_and_unscale(yn, ck["y_mu"].numpy(), ck["y_sigma"].numpy(), tn,
                              log_normalize=ck["log_normalize"], y_linthresh=lt,
                              scale_expressions=se, x_raw=x, param_names=np.array(pn))
    ytrue = unscale_targets(y, se, x, np.array(pn), tn)
    per = []
    for j, t in enumerate(tn):
        if t.startswith("sigma"):
            m = ytrue[:, j] < cap
            per.append(np.median(np.abs(np.log10(np.clip(yhat[m, j], 1e-12, None))
                                        - np.log10(np.clip(ytrue[m, j], 1e-12, None)))))
    phys = float(np.mean(per))
    if "Om" in pn:
        om = x[:, pn.index("Om")]
    else:
        om = (x[:, pn.index("omega_cdm")] + x[:, pn.index("omega_b")]) / x[:, pn.index("h")] ** 2
    bm = (om >= band[0]) & (om < band[1])
    full = emulator_error_summary(yhat, ytrue, tn)
    bnd = emulator_error_summary(yhat[bm], ytrue[bm], tn)
    sig = [t for t in tn if t.startswith("sigma")]
    rho = [t for t in tn if t.startswith("rho")]
    f = lambda s, names, k: 100 * np.mean([s[n][k] for n in names])
    return dict(epoch=ck.get("epoch"), phys=phys,
                sig_p50=f(full, sig, "p50"), sig_p90=f(full, sig, "p90"),
                band_p50=f(bnd, sig, "p50"), band_p90=f(bnd, sig, "p90"),
                rho_p50=f(full, rho, "p50"), band_rho_p50=f(bnd, rho, "p50"),
                n_band=int(bm.sum()), model=ck["model_kwargs"], ln=ck["log_normalize"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--tracer", required=True)
    ap.add_argument("--cap", type=float, default=100.0)
    ap.add_argument("--band", default="0.25,0.45")
    a = ap.parse_args()
    band = tuple(float(v) for v in a.band.split(","))
    print(f"{'ckpt':60s} {'epoch':>6s} {'phys':>9s} {'sigp50%':>8s} {'sigp90%':>8s} "
          f"{'band50%':>8s} {'band90%':>8s} {'rho50':>7s} {'brho50':>7s}  model")
    for p in a.paths:
        r = score(p, a.tracer, a.cap, band)
        print(f"{p[-60:]:60s} {r['epoch']!s:>6s} {r['phys']:9.3e} {r['sig_p50']:8.3f} "
              f"{r['sig_p90']:8.3f} {r['band_p50']:8.3f} {r['band_p90']:8.3f} "
              f"{r['rho_p50']:7.4f} {r['band_rho_p50']:7.4f}  {r['model']} ln={r['ln']}")
