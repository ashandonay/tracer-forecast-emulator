#!/usr/bin/env python
"""Reduce LSS randoms to the rest of what the windowed covariance needs from them.

Beside the thecov kernels (`nersc_make_window_ffts.py`), a windowed forecast reads the
randoms for a few integrals of the FKP-weighted density, two histograms that rescale the
shot noise with N_tracers, and the window matrix that goes on the derivatives. This makes
all of them from the catalogs. With the shot noise itself (`make_shot_noise.py`), the
forecast can then run on a machine that has no catalogs:

    python nersc_make_survey_integrals.py --joblist joblist_bao.tsv joblist_shapefit.tsv \\
        --lss-dir <LSScats dir> --out-dir $SCRATCH/tfe_tables/dr2

It writes `survey_integrals/{bin}_survey_integrals.npz`, read by
`windowed_cov._attach_survey_integrals`, and `window_matrices/win_{bin}.npy`, read by
`window_matrix.load_wmatrix`. Finished files are skipped.

Needs numpy, fitsio, cosmoprimo and pypower, with `nersc_make_window_ffts.py` beside it for
the randoms selection, and nothing from this repo. The arithmetic is that of
`windowed_cov` (`_nx_hist`, `_nxz_hist`) and
`window_matrix.build_window`, which are what DR1 uses.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from nersc_make_window_ffts import load      # first: it pins the BLAS threads

import numpy as np

NX_BINS, NXZ_BINS = 2000, (400, 200)         # windowed_cov._NX_HIST_BINS, _NXZ_HIST_BINS
BOXES, NMESH = (60000.0, 20000.0, 5000.0), 256      # window_matrix._BOXES, _NMESH


def _bins(x, n):
    edges = np.linspace(x.min(), x.max(), n + 1)
    return np.clip(np.searchsorted(edges, x, side="right") - 1, 0, n - 1)


def _means(cell, n, w, *columns):
    """WEIGHT summed in each occupied cell, and the weighted means of `columns` there."""
    tot = np.bincount(cell, weights=w, minlength=n)
    keep = tot > 0
    return [np.bincount(cell, weights=w * c, minlength=n)[keep] / tot[keep]
            for c in columns] + [tot[keep]]


def survey_integrals(z, w, nx, alpha, p0) -> dict:
    """The integrals and histograms; see `windowed_cov`."""
    wf = 1.0 / (1.0 + nx * p0)
    out = {f"I{i}{j}": alpha * float((nx ** (i - 1) * wf ** j * w).sum())
           for i, j in ((2, 2), (4, 4), (3, 4), (2, 4))}

    ix = _bins(nx, NX_BINS)
    out["nx"], out["nx_weight"] = _means(ix, NX_BINS, w, nx)
    nb_x, nb_z = NXZ_BINS
    flat = _bins(nx, nb_x) * nb_z + _bins(z, nb_z)
    out["nxz_nx"], out["nxz_z"], out["nxz_weight"] = _means(flat, nb_x * nb_z, w, nx, z)
    del ix, flat
    return out


def window(pos, w):
    from pypower import CatalogSmoothWindow, PowerSpectrumSmoothWindow
    extent = float((pos.max(axis=0) - pos.min(axis=0)).max())
    wins = [CatalogSmoothWindow(
        randoms_positions1=pos, randoms_weights1=w, edges={"step": 2 * np.pi / box},
        projs=(0, 2, 4, 6, 8), los="firstpoint", boxsize=box, nmesh=NMESH,
        position_type="pos", dtype="f8").poles
        for box in (*BOXES[:-1], max(BOXES[-1], 1.25 * extent))]
    return PowerSpectrumSmoothWindow.concatenate_x(*wins, frac_nyq=0.9)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--joblist", type=Path, nargs="+", required=True,
                    help="kernel job list(s): label, parent, zmin, zmax, fkp_p0, n_factor")
    ap.add_argument("--lss-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", help="only these bins")
    ap.add_argument("--skip-windows", action="store_true", help="the integrals only")
    a = ap.parse_args()
    if not a.skip_windows:
        import pypower  # noqa: F401  (fail before the long reads)
    from cosmoprimo.fiducial import DESI

    jobs = {}
    for path in a.joblist:
        for line in path.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                label, parent, zmin, zmax, p0, nf = line.split()[:6]
                if float(nf) == 1.0 and (not a.labels or label in a.labels):
                    jobs[label] = (parent, float(zmin), float(zmax), float(p0))
    zg = np.linspace(0.0, 5.0, 5001)
    chi = np.asarray(DESI().comoving_radial_distance(zg), dtype="f8")

    for label, (parent, zmin, zmax, p0) in jobs.items():
        table = a.out_dir / "survey_integrals" / f"{label}_survey_integrals.npz"
        win = a.out_dir / "window_matrices" / f"win_{label}.npy"
        todo = [p for p in (table, win) if not p.exists() and not (p is win and a.skip_windows)]
        if not todo:
            print(f"{label}: done already, skipped", flush=True)
            continue
        t0 = time.time()
        unit, dist, w, wfkp, nx, alpha = load(a.lss_dir, parent, zmin, zmax, p0)
        pos = unit * dist[:, None]
        del unit
        print(f"{label}: {len(w):,} randoms, alpha {alpha:.6f}, read in "
              f"{time.time() - t0:.0f} s", flush=True)
        for p in todo:
            t0 = time.time()
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(f"{p.stem}.tmp{p.suffix}")
            if p is table:
                d = survey_integrals(np.interp(dist, chi, zg), w, nx, alpha, p0)
                np.savez(tmp, **d, alpha=alpha, label=label, parent=parent, zmin=zmin,
                         zmax=zmax, fkp_p0=p0, n_randoms=len(w))
            else:
                window(pos, w * wfkp).save(str(tmp))
            os.replace(tmp, p)
            print(f"  wrote {p} in {time.time() - t0:.0f} s", flush=True)
        del pos, dist, w, wfkp, nx
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
