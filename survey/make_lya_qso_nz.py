#!/usr/bin/env python
"""Vendor the DR1 Lya x QSO tracer redshift distribution.

The Lya x QSO cross-correlation uses the quasars at z > 1.77 of DESI's DR1 Lya
quasar catalog (DR1 VAC zlya v1.0, qso_cat_dr1_main_dark_healpix_zlya-v0.fits,
ZWARN 0 or 4). Its count reproduces DESI 2024 IV Table 1's 709,565 tracers
exactly. This writes the count per Delta z = 0.05 bin; bao/lya.py divides by the
comoving volume of the footprint at its own cosmology.

The same catalog fixes what Table 1's 531,000 "Lya region A" quasars are: the
quasars at z > 1.988 (530,670), i.e. every quasar whose region A (rest frame
up to 1205 A) reaches the 3600 A blue limit. That count includes the
1.99 < z < 2.1 quasars that are also in the QSO BAO bin; the quasars beyond that
bin are the 448,995 at z > 2.1. The header records both.

Writes data/dr1/lya/dr1_lya_qso_tracer_counts.csv (z_lo, z_hi, n).

Usage (from survey/):
    python make_lya_qso_nz.py --check
    python make_lya_qso_nz.py --install
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

_SRC = Path.home() / "data" / "desi" / "lya_dr1" / "zlya_v1.0" / "qso_cat_dr1_main_dark_healpix_zlya-v0.fits"
_INSTALL = Path(__file__).resolve().parents[1] / "src" / "tracer_forecast_emulator" / "data" / "dr1" / "lya"
_Z_TRACER_MIN = 1.77
_EDGES = np.round(np.arange(1.75, 4.60 + 1e-9, 0.05), 3)


def build(src: Path):
    from astropy.io import fits

    d = fits.getdata(src, "QSOCAT")
    z = np.asarray(d["Z"], float)
    if not np.all(np.isin(d["ZWARN"], [0, 4])):
        raise ValueError("expected the catalog's ZWARN cut (0 or 4) to be applied already")
    tracers = z[z > _Z_TRACER_MIN]
    counts, _ = np.histogram(tracers, _EDGES)
    meta = dict(n_tracers=int(tracers.size), n_above_edges=int(np.sum(tracers >= _EDGES[-1])),
                n_z_gt_1p988=int(np.sum(z > 1.988)), n_z_gt_2p1=int(np.sum(z > 2.1)))
    return np.column_stack([_EDGES[:-1], _EDGES[1:], counts]), meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=_SRC)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("SCRATCH", Path.home() / "scratch"))
                    / "lya_qso_nz_check")
    a = ap.parse_args()
    if a.check == a.install:
        ap.error("pass exactly one of --check / --install")
    table, meta = build(a.src)
    out = _INSTALL if a.install else a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    p = out / "dr1_lya_qso_tracer_counts.csv"
    np.savetxt(p, table, delimiter=",", fmt=("%.2f", "%.2f", "%d"), comments="# ",
               header=(f"DESI DR1 VAC zlya v1.0 ({a.src.name}), z > {_Z_TRACER_MIN}, ZWARN 0|4: "
                       f"{meta['n_tracers']} tracers ({meta['n_above_edges']} above the last edge); "
                       f"z > 1.988: {meta['n_z_gt_1p988']}, z > 2.1: {meta['n_z_gt_2p1']}\n"
                       "z_lo,z_hi,n"))
    print(meta)
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
