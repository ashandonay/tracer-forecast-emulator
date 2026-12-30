#!/usr/bin/env python
"""Reduce LSS randoms to the window FFTs that thecov's kernels are computed from.

The kernels cost hours per bin, but see the randoms only through FFTs of
W12 = w_FKP^2 w and W22 = n w_FKP^2 w on a coarse mesh, each times products of up to
four line-of-sight components. This makes those FFTs, in minutes and from the
catalogues alone, so the long part can run on any machine without them:

    python nersc_make_window_ffts.py --joblist joblist_bao.tsv --lss-dir <LSScats dir> \\
        --out-dir $SCRATCH/tfe_tables/dr2/window_ffts
    python bao/thecov_kernels.py --ffts LRG1_window_ffts.npz --label LRG1 ... --out ...

Needs numpy, scipy, fitsio and cosmoprimo, and nothing from this repo.

The result is that of `thecov.SurveyGeometry` with `kmax_window=0.02` (pypower's mesh:
box twice the survey, TSC, third-order interlacing, compensated). It is faster for two
reasons: the components of a unit vector satisfy x^2 + y^2 + z^2 = 1, so the 22 fields
per family are sums of the 15 quartic ones, and all are painted in one pass. Randoms
selection, density and alpha follow `thecov_kernels._load_randoms`, at the fiducial
cosmology and n_factor 1. `--check KERNELS` compares with a kernel file's own FFTs.
"""
from __future__ import annotations

import argparse
import itertools as itt
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

CELL = np.pi / 0.02 / (1.0 + 1e-9)      # thecov's cell size for kmax_window = 0.02
INTERLACING = 3
QUARTIC = list(itt.combinations_with_replacement(range(3), 4))
CHUNK = 400_000


def load(lss_dir, parent, zmin, zmax, p0):
    """Positions, WEIGHT, w_FKP and density of the in-bin randoms, and alpha."""
    import fitsio
    from cosmoprimo.fiducial import DESI
    cols = ["RA", "DEC", "Z", "WEIGHT", "NX", "WEIGHT_FKP"]
    parts = []
    for cap in ("NGC", "SGC"):
        for i in (0, 1):
            d = fitsio.read(str(lss_dir / f"{parent}_{cap}_{i}_clustering.ran.fits"), columns=cols)
            parts.append(d[(d["Z"] > zmin) & (d["Z"] < zmax)])
    r = {c: np.concatenate([d[c] for d in parts]).astype("f8") for c in cols}
    del parts
    nz = (1.0 / r["WEIGHT_FKP"] - 1.0) / p0
    if "+" not in parent:
        dev = np.median(np.abs(nz / np.maximum(r["NX"], 1e-30) - 1.0))
        if dev > 1e-6:
            raise SystemExit(f"{parent}: WEIGHT_FKP does not invert to NX at P0={p0:g} ({dev:.1e})")
    wfkp = 1.0 / (1.0 + nz * p0)
    dist = DESI().comoving_radial_distance(r["Z"])
    ra, dec = np.radians(r["RA"]), np.radians(r["DEC"])
    unit = np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    tot = 0.0
    for cap in ("NGC", "SGC"):
        d = fitsio.read(str(lss_dir / f"{parent}_{cap}_clustering.dat.fits"), columns=["Z", "WEIGHT"])
        tot += float(d["WEIGHT"][(d["Z"] > zmin) & (d["Z"] < zmax)].sum())
    return unit, dist, r["WEIGHT"], wfkp, nz, tot / float(r["WEIGHT"].sum())


def window_ffts(unit, dist, w, wfkp, nz, alpha, threads):
    """(fields, boxsize, nmesh): the 30 quartic fields' FFTs, [family * 15 + quartic]."""
    from scipy.sparse import csc_matrix
    pos = unit * dist[:, None]
    lo, hi = pos.min(axis=0), pos.max(axis=0)
    n = int(np.ceil((hi - lo).max() * 2.0 / CELL))
    n += n % 2
    box = n * CELL
    offset = 0.5 * (lo + hi) - box / 2.0

    def paint(args):
        shift, starts = args
        out = np.zeros((n ** 3, 30))
        for a in starts:
            s = slice(a, a + CHUNK)
            g = (pos[s] - offset) / CELL + shift
            i0 = np.floor(g + 0.5).astype(np.int64)
            d = g - i0
            t = np.stack([0.5 * (0.5 - d) ** 2, 0.75 - d ** 2, 0.5 * (0.5 + d) ** 2], axis=1)
            ix = (i0[:, None, :] + np.arange(-1, 2)[None, :, None]) % n
            cell = ((ix[:, :, None, None, 0] * n + ix[:, None, :, None, 1]) * n
                    + ix[:, None, None, :, 2]).reshape(-1)
            mass = (t[:, :, None, None, 0] * t[:, None, :, None, 1]
                    * t[:, None, None, :, 2]).reshape(-1)
            u, base = unit[s], w[s] * wfkp[s] ** 2
            m = np.empty((len(u), 30))
            for q, (i, j, k, l) in enumerate(QUARTIC):
                m[:, q] = base * u[:, i] * u[:, j] * u[:, k] * u[:, l]
            m[:, 15:] = m[:, :15] * nz[s][:, None]
            out += csc_matrix((mass, cell, np.arange(len(u) + 1) * 27), shape=(n ** 3, len(u))) @ m
        return out

    kc = 2 * np.pi * np.fft.fftfreq(n)
    ksum = kc[:, None, None] + kc[None, :, None] + kc[None, None, :]
    c = np.sinc(0.5 / np.pi * kc) ** 3
    comp = c[:, None, None] * c[None, :, None] * c[None, None, :]
    starts = np.arange(0, len(pos), CHUNK)
    fields = np.zeros((30, n, n, n), dtype=np.complex128)
    with ThreadPoolExecutor(threads) as pool:
        for s in range(INTERLACING):
            shift = s / INTERLACING
            mesh = sum(pool.map(paint, [(shift, starts[t::threads]) for t in range(threads)]))
            phase = np.exp(1j * shift * ksum)
            for f in range(30):
                fields[f] += np.fft.fftn(mesh[:, f].reshape(n, n, n)) * phase
    return fields * alpha / INTERLACING / comp, box, n


def _expand(fields):
    """thecov's 44 labelled FFTs from the 30 quartic ones (as thecov_kernels does)."""
    at = {q: i for i, q in enumerate(QUARTIC)}
    out = {}
    for f, fam in enumerate(("12", "22")):
        def quartic(*ax):
            return fields[f * 15 + at[tuple(sorted(ax))]]
        for i, j in itt.combinations_with_replacement(range(3), 2):
            out[fam + "xyz"[i] + "xyz"[j]] = sum(quartic(i, j, k, k) for k in range(3))
        out[fam] = sum(out[fam + 2 * x] for x in "xyz")
        for q in QUARTIC:
            out[fam + "".join("xyz"[i] for i in q)] = quartic(*q)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joblist", type=Path, nargs="+", required=True,
                    help="kernel job list(s): label, parent, zmin, zmax, fkp_p0, n_factor")
    ap.add_argument("--lss-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", help="only these bins")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--check", type=Path, help="kernel file to compare with; one bin, writes nothing")
    a = ap.parse_args()

    jobs = {}
    for path in a.joblist:
        for line in path.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                label, parent, zmin, zmax, p0, nf = line.split()[:6]
                if float(nf) == 1.0 and (not a.labels or label in a.labels):
                    jobs[label] = (parent, float(zmin), float(zmax), float(p0))
    for label, (parent, zmin, zmax, p0) in jobs.items():
        out = a.out_dir / f"{label}_window_ffts.npz"
        if out.exists() and not a.check:
            print(f"{label}: {out} exists, skipped", flush=True)
            continue
        t0 = time.time()
        cat = load(a.lss_dir, parent, zmin, zmax, p0)
        t1 = time.time()
        fields, box, n = window_ffts(*cat, a.threads)
        print(f"{label}: {len(cat[1]):,} randoms, alpha {cat[5]:.6f}, box {box:.1f} Mpc/h, "
              f"nmesh {n}; read {t1 - t0:.0f} s, FFTs {time.time() - t1:.0f} s", flush=True)
        if a.check:
            import pickle
            ref = pickle.loads(a.check.read_bytes())
            new = _expand(fields)
            dev = max(np.abs(new[k] - ref._W[k]).max() / np.abs(ref._W[k]).max() for k in ref._W)
            print(f"  against {a.check.name}: nmesh {ref.nmesh}, alpha {ref.alpha / cat[5] - 1:.1e}, "
                  f"largest FFT difference {dev:.1e} of the peak, {len(ref._W)} fields")
            continue
        a.out_dir.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.npz")
        np.savez(tmp, fields=fields, boxsize=box, nmesh=n, alpha=cat[5], label=label,
                 parent=parent, zmin=zmin, zmax=zmax, fkp_p0=p0)
        tmp.rename(out)
        print(f"  wrote {out} ({out.stat().st_size / 1e6:.0f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
