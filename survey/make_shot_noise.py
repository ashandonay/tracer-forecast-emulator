#!/usr/bin/env python
"""Shot noise of DESI's power spectrum estimator for one tracer bin, against density.

    python make_shot_noise.py --lss-dir ~/data/desi/lss_dr1            # every DR1 bin
    python make_shot_noise.py --lss-dir ~/data/desi/lss_dr1 --bins LRG2
    python make_shot_noise.py --lss-dir <dir> --bins BGS:BGS_BRIGHT-21.35:0.1:0.4:7000 \\
        --out-dir <dir> --n-range 0.004 32                             # another catalog

The value is N / A of DESI 2024 II, summed over the two caps, with w = WEIGHT * w_FKP:

    N = sum_D w^2 + alpha^2 sum_R w^2        Eq. (10.6)
    A = alpha / dV * sum_cells n_D n_R       Eq. (10.5), pypower.normalization

N takes the galaxies' own weights. The randoms' WEIGHT carries another factor of the
completeness with an arbitrary overall scale, so alpha sum_R w^2 does not estimate
sum_D w^2. DESI paints 18 files of randoms per cap; two are enough here, because the
random term of N is scaled to 18 and A pairs galaxies with randoms.

w_FKP = 1 / (1 + f n P0) is recomputed at f times the catalog's density, for a grid of
f. Everything else is held at the catalog: the value does not carry the 1/f of a denser
sample, which `windowed_cov` applies through its density rescale.

Needs numpy, fitsio, cosmoprimo and pypower, and no part of this package, so it also runs
where the catalogs are.
"""
import argparse
import os
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np

# label: (catalog, zmin, zmax, FKP P0 [Mpc^3/h^3]) for DR1.
DR1_BINS = {
    "BGS": ("BGS_BRIGHT-21.5", 0.1, 0.4, 7000.0),
    "LRG1": ("LRG", 0.4, 0.6, 10000.0),
    "LRG2": ("LRG", 0.6, 0.8, 10000.0),
    "LRG3": ("LRG", 0.8, 1.1, 10000.0),
    "LRG3_ELG1": ("LRG+ELG_LOPnotqso", 0.8, 1.1, 6243.51),
    "ELG2": ("ELG_LOPnotqso", 1.1, 1.6, 4000.0),
    "QSO": ("QSO", 0.8, 2.1, 6000.0),
}
N_RANGE = (0.008, 32.0)     # covers every DR1 training box (util.ntracers_range)
RANDOM_FILES, DESI_RANDOM_FILES = 2, 18
CELL = 10.0       # Mpc/h, Eq. (10.5)


def read(path, zmin, zmax, p0, chi):
    """(positions, WEIGHT, n P0) of the objects in the bin.

    The density is the one DESI's FKP weight was made with, which for a combined
    catalog is not its NX column (`thecov_kernels._load_randoms`)."""
    import fitsio
    d = fitsio.read(str(path), columns=["RA", "DEC", "Z", "WEIGHT", "WEIGHT_FKP"])
    d = d[(d["Z"] > zmin) & (d["Z"] < zmax)]
    r, ra, dec = chi(d["Z"]), np.radians(d["RA"]), np.radians(d["DEC"])
    pos = np.column_stack([r * np.cos(dec) * np.cos(ra), r * np.cos(dec) * np.sin(ra),
                           r * np.sin(dec)])
    return pos, d["WEIGHT"].astype("f8"), 1.0 / d["WEIGHT_FKP"].astype("f8") - 1.0


def cap_terms(lss_dir, parent, cap, zmin, zmax, p0, chi, factors):
    """(N, A) of one cap at each density factor."""
    from pypower import CatalogMesh
    from pypower.fft_power import normalization

    dpos, dw, dn = read(lss_dir / f"{parent}_{cap}_clustering.dat.fits", zmin, zmax, p0, chi)
    ran = [read(lss_dir / f"{parent}_{cap}_{i}_clustering.ran.fits", zmin, zmax, p0, chi)
           for i in range(RANDOM_FILES)]
    rpos, rw, rn = (np.concatenate(x) for x in zip(*ran))
    out = []
    for f in factors:
        d, r = dw / (1.0 + f * dn), rw / (1.0 + f * rn)
        alpha = d.sum() / r.sum()
        mesh = CatalogMesh(dpos, data_weights=d, randoms_positions=rpos, randoms_weights=r,
                           cellsize=2 * CELL, position_type="pos")
        out.append(((d * d).sum() + alpha ** 2 * (r * r).sum() * RANDOM_FILES / DESI_RANDOM_FILES,
                    float(np.real(normalization(mesh, resampler="cic", cellsize=CELL)))))
    return np.array(out).T


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lss-dir", type=Path, required=True,
                    help="directory of *_clustering.{dat,ran}.fits")
    ap.add_argument("--bins", nargs="+", default=list(DR1_BINS),
                    help="DR1 bin names, or LABEL:CATALOGUE:ZMIN:ZMAX:P0")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1]
                    / "src/tracer_forecast_emulator/data/dr1/shot_noise")
    ap.add_argument("--points", type=int, default=19,
                    help="densities to tabulate, log-spaced, besides 1 (default 19; 10 "
                         "keep the spline through them within about 0.02%% of that)")
    ap.add_argument("--n-range", type=float, nargs=2, default=N_RANGE, metavar=("LOW", "HIGH"),
                    help="densities to cover, relative to the catalog's; has to contain "
                         "the release's training box (default %(default)s)")
    args = ap.parse_args()
    factors = np.sort(np.append(np.geomspace(*args.n_range, args.points), 1.0))

    from cosmoprimo.fiducial import DESI
    zz = np.linspace(0.0, 4.0, 40001)
    dist = DESI().comoving_radial_distance(zz)
    chi = lambda z: np.interp(z, zz, dist)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for b in args.bins:
        label, *spec = b.split(":")
        parent, zmin, zmax, p0 = (spec[0], *map(float, spec[1:])) if spec else DR1_BINS[label]
        t0 = time.time()
        num, norm = sum(cap_terms(args.lss_dir, parent, cap, zmin, zmax, p0, chi, factors)
                        for cap in ("NGC", "SGC"))
        out = args.out_dir / f"{label}_shot_noise.csv"
        tmp = out.with_suffix(".tmp")
        with open(tmp, "w") as fh:
            fh.write("n_factor,shot_noise,fkp_p0\n")
            for f, v in zip(factors, num / norm):
                fh.write(f"{f:.8g},{v:.8g},{p0:.8g}\n")
        os.replace(tmp, out)
        at1 = float((num / norm)[factors == 1.0][0])
        print(f"{label}: {at1:.2f} Mpc^3/h^3 at the catalog's density "
              f"({time.time() - t0:.0f} s) -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
