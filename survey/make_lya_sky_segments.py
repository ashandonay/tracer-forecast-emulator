#!/usr/bin/env python
"""Per-segment DR1 Lya forest noise, with sky positions, for the sky-coverage check.

make_lya_noise.py reduces every forest segment (one sightline in one absorber-
redshift bin) to a coverage-weighted histogram in log10(P_N) and throws away
where the sightline is. That is enough for a forecast that treats the
sightline density as uniform over the footprint. DR1's density is not uniform:
the pass count varies across the sky, and in the noise-dominated regime the
Fisher information goes as the area integral of n_eff^2, so a uniform mean
underestimates it.

This keeps each segment's sky position, so bao/lya_sky_check.py can bin the
sky at any scale. The P_N and coverage of a segment are computed exactly as in
make_lya_noise.py (same worker logic, same noise offset `mln._noise_offset`:
var_lss_mod * var_lss, with region B's Lyb part kept as noise), so summing the segments over the sky
reproduces the vendored histograms. Quasar tracer positions (z > 1.77, the
cross-correlation sample) come from the zlya catalog, as in make_lya_qso_nz.py.

The output is a scratch file, not vendored data: about 10^7 segments.

Usage (from survey/, emulator env):
    python make_lya_sky_segments.py [--workers 16]
        -> $SCRATCH/lya_sky/lya_sky_segments.npz
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_lya_noise as mln  # noqa: E402
import make_lya_qso_nz as mqz  # noqa: E402


def _segments(args):
    """One delta file -> per-segment (ra, dec, zbin, log10 P_N, coverage)."""
    path, own, lya, var_mod = args
    with fits.open(path) as h:
        lam = np.asarray(h["LAMBDA"].data, float)
        meta = h["METADATA"].data
        w = np.asarray(h["WEIGHT"].data, float)
    ra_f, dec_f = np.asarray(meta["RA"], float), np.asarray(meta["DEC"], float)
    dlam = float(np.median(np.diff(lam)))
    var_lss = mln._noise_offset(lam, own, lya, var_mod)
    zbin = np.digitize(lam / mln._LYA_REST - 1.0, mln._Z_EDGES) - 1
    nz = len(mln._Z_EDGES) - 1
    in_range = (zbin >= 0) & (zbin < nz)
    n_grid = np.bincount(zbin[in_range], minlength=nz).astype(float)
    out = {k: [] for k in ("ra", "dec", "zbin", "logpn", "cov")}
    for i in range(w.shape[0]):
        valid = (w[i] > 0) & in_range
        if not valid.any():
            continue
        s2 = 1.0 / w[i, valid] - var_lss[valid]
        good = s2 > 0
        zb = zbin[valid][good]
        inv = 1.0 / s2[good]
        cnt = np.bincount(zb, minlength=nz).astype(float)
        sum_inv = np.bincount(zb, weights=inv, minlength=nz)
        has = np.nonzero(cnt > 0)[0]
        p_n = dlam * cnt[has] / sum_inv[has]
        out["ra"].append(np.full(has.size, ra_f[i]))
        out["dec"].append(np.full(has.size, dec_f[i]))
        out["zbin"].append(has.astype(np.int16))
        out["logpn"].append(np.log10(p_n))
        out["cov"].append(cnt[has] / n_grid[has])
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


def build_region(region: str, workers: int):
    src = mln._SRC[region]
    own_l, _, own_v = mln._var_func(src)
    lya_l, _, lya_v = mln._var_func(mln._SRC["A"])
    var_mod = mln._var_lss_mod(src)
    files = sorted(glob.glob(str(src / "Delta" / "delta-*.fits.gz")))
    parts = {k: [] for k in ("ra", "dec", "zbin", "logpn", "cov")}
    with Pool(workers, maxtasksperchild=50) as pool:
        for r in pool.imap(_segments, [(f, (own_l, own_v), (lya_l, lya_v), var_mod) for f in files], chunksize=4):
            for k in parts:
                parts[k].append(r[k])
    seg = {k: np.concatenate(v) for k, v in parts.items()}
    return dict(ra=seg["ra"].astype(np.float32), dec=seg["dec"].astype(np.float32),
                zbin=seg["zbin"].astype(np.int16), logpn=seg["logpn"].astype(np.float32),
                cov=seg["cov"].astype(np.float32))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("SCRATCH", Path.home() / "scratch"))
                    / "lya_sky" / "lya_sky_segments.npz")
    a = ap.parse_args()
    out = {}
    for region in ("A", "B"):
        seg = build_region(region, a.workers)
        out.update({f"{k}_{region}": v for k, v in seg.items()})
        print(f"region {region}: {seg['ra'].size:,} segments")
    q = fits.getdata(mqz._SRC, "QSOCAT")
    z = np.asarray(q["Z"], float)
    keep = z > mqz._Z_TRACER_MIN
    # Picca stores forest RA/DEC in radians; the catalog's TARGET_RA/DEC are degrees.
    out.update(qso_ra=np.radians(np.asarray(q["TARGET_RA"], float)[keep]).astype(np.float32),
               qso_dec=np.radians(np.asarray(q["TARGET_DEC"], float)[keep]).astype(np.float32),
               qso_z=z[keep].astype(np.float32))
    print(f"quasar tracers: {int(keep.sum()):,}")
    out.update(z_edges=mln._Z_EDGES, qso_z_edges=mqz._EDGES)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
