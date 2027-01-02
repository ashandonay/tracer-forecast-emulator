#!/usr/bin/env python
"""Build `data/dr1/desi_syst_shapefit.csv`, ShapeFit's systematic covariance against N_tracers.

    python make_desi_syst.py --workers 12            # write the table, a few minutes
    python make_desi_syst.py --check --tracers QSO   # rebuild and compare with the stored one

DESI adds its systematics to the power spectrum covariance. Its public DR1 files give each
piece:

  - HOD and prior-weight effect: the matrix `covariance_hod_spectrum-poles-rotated_*`
  - window rotation and imaging: templates in the `syst-hod` likelihood's window, each
    marginalized with the `prior_variance` stored beside it

Their sum is added to the forecast's own power spectrum covariance at each tracer count, at
DESI's fiducial cosmology and in the labels' configuration. The table holds the increase of
the parameter covariance, in (ln qiso, ln qap, ln f_sigmar, m).

Needs `init_desi_data.py --what fs` and the ShapeFit survey kernels.
"""
import argparse
import csv
import multiprocessing
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from tracer_forecast_emulator.desi_syst import (
    SHAPEFIT_PAIRS, SHAPEFIT_QUANTITIES, desi_syst_cov)
from tracer_forecast_emulator.util import ntracers_range, tracers_for

OUT = Path(__file__).resolve().parents[1] / "src/tracer_forecast_emulator/data/dr1/desi_syst_shapefit.csv"
COLUMNS = [f"{SHAPEFIT_QUANTITIES[i]}*{SHAPEFIT_QUANTITIES[j]}" for i, j in SHAPEFIT_PAIRS]


def spectrum_systematics(tracer, edges):
    """DESI's systematic covariance of (P0, P2) on the k bins ``edges``."""
    import h5py
    from tracer_forecast_emulator.shapefit import compare_to_desi as cmp

    bundle = cmp.fs_bundle(tracer, "hod")
    sample = bundle.name.split("_syst-hod_")[1]
    hod = cmp.read_desi_cov(bundle.parent / "covariance" / f"covariance_hod_spectrum-poles-rotated_{sample}", edges)
    with h5py.File(bundle, "r") as f:
        theory = f["window/theory"]
        labels = [x.decode() for x in theory["labels_values"][()]]
        if labels != ["spectrum", "rotation", "photo"]:
            raise ValueError(f"{bundle.name}: unexpected window columns {labels}")
        variance = np.concatenate([theory[k].attrs["prior_variance"] for k in labels[1:]])
        ells, file_edges = cmp._read_observable_grid(f["window/observable/spectrum"])
        rows = cmp._select_rows(ells, file_edges, edges)
        templates = f["window/value"][()][rows][:, -len(variance):]
    cov = hod + (templates * variance) @ templates.T
    return 0.5 * (cov + cov.T)


def parameter_systematics(task):
    """(tracer, N_tracers) -> increase of the 4x4 covariance when DESI's matrix is added."""
    from tracer_forecast_emulator.shapefit import compare_to_desi as cmp, fourier_space as fs

    tracer, n = task
    sample = {**cmp.FID_SAMPLE, "N_tracers": n}
    info = fs.build_prod_likelihood(sample, tracer_bin=tracer)
    stat = info["cov_components"]["C_total"]
    k = np.asarray(info["observable"].k[0], dtype=float)
    dk = float(np.median(np.diff(k)))
    edges = np.column_stack([k - dk / 2, k + dk / 2])
    total = fs.build_prod_likelihood(sample, tracer_bin=tracer,
                                     cov_override=stat + spectrum_systematics(tracer, edges))
    values = np.array([1.0, 1.0, float(info["f_sigmar_ref"]), 1.0])
    increase = fs._sf_fisher_reduction(total) - fs._sf_fisher_reduction(info)
    print(f"{tracer} N={n:.4g}", flush=True)
    return 0.5 * (increase + increase.T) / np.outer(values, values)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracers", nargs="+", default=list(tracers_for("shapefit")))
    ap.add_argument("--points", type=int, default=15, help="counts per tracer, log-spaced over util.ntracers_range")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true", help="compare with the stored table instead of writing")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if not args.check and args.out == OUT and set(args.tracers) != set(tracers_for("shapefit")):
        ap.error("the stored table holds every tracer; use --check or --out with a subset")

    tasks = [(t, float(n)) for t in args.tracers for n in np.geomspace(*ntracers_range(t), args.points)]
    with multiprocessing.get_context("spawn").Pool(args.workers, maxtasksperchild=20) as pool:
        covs = pool.map(parameter_systematics, tasks, chunksize=1)
    if args.check:
        for tracer in args.tracers:
            worst = 0.0
            for (t, n), cov in zip(tasks, covs):
                if t == tracer:
                    sigma = np.sqrt(np.diag(cov))
                    worst = max(worst, np.abs((desi_syst_cov("shapefit", t, n) - cov) / np.outer(sigma, sigma)).max())
            print(f"{tracer}: largest change {worst:.1e} of the systematic variances")
        return
    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["tracer", "N_tracers", *COLUMNS])
        for (t, n), cov in zip(tasks, covs):
            writer.writerow([t, f"{n:.10g}", *(f"{cov[i, j]:.7g}" for i, j in SHAPEFIT_PAIRS)])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
