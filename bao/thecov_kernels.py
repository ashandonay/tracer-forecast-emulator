"""Compute thecov survey-window kernels for one (tracer, N) and save them.

The expensive half of the windowed-covariance calculation, split out so it can
run on NERSC compute nodes while everything downstream stays local.

Why the split. The window kernels are ~2h per (tracer, N) and depend ONLY on
the survey geometry -- randoms, redshift cut, FKP weights. Assembling a
covariance from saved kernels takes minutes, and the Fisher that consumes it
needs desilike, whose NERSC version lags this box (`reference_bedcosmo_env`).
Running kernels remotely and everything else locally therefore buys the
parallelism without importing the version skew: kernels are geometry, and
geometry does not depend on a theory code.

This module deliberately imports NOTHING from the repo -- not `util` (which
pulls torch), not `fkp_analytic_cov`. Every repo-derived quantity (the FKP
pivot, the z range, the parent catalogue) arrives as an explicit argument, so
the NERSC environment needs only numpy, cosmoprimo, mockfactory, pypower,
fitsio and thecov. Generate the arguments with `scripts/make_nersc_joblist.py`,
which does use the repo config, so the two cannot drift.

Output is a pickled `SurveyGeometry` (thecov's own `save`), ~90 MB, portable.
Pull them back and feed them to `bao/nsweep_sigma_impact.py`.

Usage:
    python thecov_kernels.py --label LRG2 --parent LRG --zmin 0.6 --zmax 0.8 \
        --fkp-p0 10000 --n-factor 1.0 --lss-dir /path/to/LSScats \
        --out kernels_LRG2_n1.0.npz
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np


def _load_randoms(lss_dir, parent, zmin, zmax, fkp_p0, n_factor, alpha_from_data):
    """Randoms in the bin as a mockfactory Catalog, plus alpha.

    `n_factor` scales n(z) the way N_tracers does and RECOMPUTES
    w_FKP = 1/(1 + n P0) from the scaled density rather than reusing the
    catalogue column -- if the weights were held fixed the kernels would be
    N-independent by construction and the whole sweep would assume its answer.
    """
    import fitsio
    from mockfactory import Catalog
    from cosmoprimo.fiducial import DESI

    cosmo = DESI()
    files = [f"{parent}_{cap}_{i}_clustering.ran.fits"
             for cap in ("NGC", "SGC") for i in (0, 1)]
    cols = ["RA", "DEC", "Z", "WEIGHT", "NX"]
    chunks, n_tot = {c: [] for c in cols}, 0
    for fn in files:
        p = Path(lss_dir) / fn
        if not p.exists():
            raise FileNotFoundError(p)
        # Announced before the read, not after: on CFS this is minutes per
        # file and silence during the slowest step looks like a hang.
        print(f"  reading {fn} ({p.stat().st_size / 1e9:.1f} GB) ...",
              flush=True)
        t = time.time()
        d = fitsio.read(str(p), columns=cols)
        m = (d["Z"] > zmin) & (d["Z"] < zmax)
        n_tot += int(m.sum())
        for c in cols:
            chunks[c].append(d[c][m])
        print(f"    {m.sum():,} in ({zmin}, {zmax})  [{time.time() - t:.0f}s]",
              flush=True)
    r = {c: np.concatenate(v) for c, v in chunks.items()}
    print(f"  total randoms: {n_tot:,}", flush=True)

    dist = cosmo.comoving_radial_distance(r["Z"])
    ra, dec = np.radians(r["RA"]), np.radians(r["DEC"])
    pos = np.column_stack([dist * np.cos(dec) * np.cos(ra),
                           dist * np.cos(dec) * np.sin(ra),
                           dist * np.sin(dec)])
    nz = r["NX"].astype("f8") * n_factor
    wfkp = 1.0 / (1.0 + nz * fkp_p0)
    print(f"  <nP0> {np.mean(nz) * fkp_p0:.3f}   <w_fkp> {wfkp.mean():.4f}",
          flush=True)

    cat = Catalog(data={"POSITION": pos, "WEIGHT": r["WEIGHT"].astype("f8"),
                        "WEIGHT_FKP": wfkp, "NZ": nz})

    alpha = 1.0
    if alpha_from_data:
        tot = 0.0
        for cap in ("NGC", "SGC"):
            p = Path(lss_dir) / f"{parent}_{cap}_clustering.dat.fits"
            d = fitsio.read(str(p), columns=["Z", "WEIGHT"])
            m = (d["Z"] > zmin) & (d["Z"] < zmax)
            tot += float(d["WEIGHT"][m].sum())
        alpha = tot / float(r["WEIGHT"].sum())
        print(f"  alpha = {tot:,.0f} / {r['WEIGHT'].sum():,.0f} = {alpha:.6f}",
              flush=True)
    return cat, alpha


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True, help="tracer bin, for logging only")
    p.add_argument("--parent", required=True,
                   help="parent catalogue stem, e.g. LRG, BGS_BRIGHT-21.5")
    p.add_argument("--zmin", type=float, required=True)
    p.add_argument("--zmax", type=float, required=True)
    p.add_argument("--fkp-p0", type=float, required=True,
                   help="FKP pivot; MUST match fkp_analytic_cov.fkp_p0_for")
    p.add_argument("--n-factor", type=float, default=1.0)
    p.add_argument("--lss-dir", required=True,
                   help="directory of *_clustering.{ran,dat}.fits")
    p.add_argument("--out", required=True)
    p.add_argument("--kmodes", type=int, default=5000)
    p.add_argument("--kmax-window", type=float, default=0.02)
    # The kernels are sampled against the OBSERVABLE k-grid, so it must be set
    # on the geometry before compute_window_kernels. In the combined script that
    # happened implicitly via GaussianCovariance.set_kbins; omitting it here left
    # kmin/kmax/dk as None and crashed inside sample_kmodes -- after loading the
    # randoms, so every array task would have burned its allocation first.
    # Defaults are the pipeline's _KLIM. Kernels are only valid for the grid they
    # were built on, so changing these invalidates the cache.
    p.add_argument("--kmin", type=float, default=0.02)
    p.add_argument("--kmax", type=float, default=0.2)
    p.add_argument("--dk", type=float, default=0.005)
    p.add_argument("--nthreads", type=int, default=None)
    args = p.parse_args()

    t0 = time.time()
    print(f"[{args.label} n={args.n_factor}] loading randoms ...", flush=True)
    cat, alpha = _load_randoms(args.lss_dir, args.parent, args.zmin, args.zmax,
                               args.fkp_p0, args.n_factor, alpha_from_data=True)

    import thecov.geometry as tg
    print(f"[{args.label} n={args.n_factor}] SurveyGeometry "
          f"(kmodes={args.kmodes}, nthreads={args.nthreads or 'all'}) ...",
          flush=True)
    geom = tg.SurveyGeometry(randoms=cat, alpha=alpha,
                             kmax_window=args.kmax_window,
                             kmodes_sampled=args.kmodes,
                             nthreads=args.nthreads)
    geom.set_kbins(args.kmin, args.kmax, args.dk)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    geom.set_resume_file(args.out)
    geom.compute_window_kernels()
    geom.save(args.out)

    mb = os.path.getsize(args.out) / 1e6
    print(f"[{args.label} n={args.n_factor}] wrote {args.out} "
          f"({mb:.0f} MB) in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
