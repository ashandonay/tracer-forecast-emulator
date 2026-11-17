#!/usr/bin/env python
"""Vendor DESI DR1's Lya flux nuisance measurements for the Lya forecast.

The Lya forecast needs, per absorber redshift, the 1D flux power P_1D(k_par)
(it sets the aliasing noise P_1D / n_eff) and the 3D flux model's redshift-space
and nonlinear parameters. All come from the DESI DR1 P1D measurement,
Karacayli et al. 2025 (arXiv:2505.07974), released on Zenodo
(doi:10.5281/zenodo.16943723, CC-BY-4.0, data_points.tar):

  * desi_y1_baseline_p1d_sb1subt_qmle_power_estimate_contcorr_v3.fits,
    HDU P1D_BLIND: the baseline QMLE P1D. `PSMOOTH` is its smoothed version, used
    here; k in s/km, P in km/s. It is blinded (DESI's small multiplicative
    blinding), which is immaterial for a forecast.
  * fig_14_beta.txt: the Lya RSD parameter beta_F(z) (baseline column).
  * fig_15_arinyo_params.txt: Arinyo-i-Prats et al. 2015 nonlinear parameters
    q1, A_v, b_v, c_v (their Eq. 3.6 D_NL) fitted per redshift.

These are nuisance measurements, not BAO results (no-fudge rule, amended
2026-11-16 for Lya nuisance fiducials). The flux bias b_F is not tabulated here:
it is a two-number fit quoted in text and carried as constants in bao/lya.py.

Writes two CSVs:
    data/dr1/lya/dr1_p1d_smooth.csv     z, k_skm, p1d_kms
    data/dr1/lya/dr1_lya_flux_params.csv  z, beta_F, q1, A_v, b_v, c_v

Usage (from survey/):
    python make_lya_p1d.py --check
    python make_lya_p1d.py --install
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

_SRC = Path.home() / "data" / "desi" / "lya_dr1" / "p1d_karacayli2025"
_INSTALL = Path(__file__).resolve().parents[1] / "src" / "tracer_forecast_emulator" / "data" / "dr1" / "lya"
_P1D_FILE = "desi_y1_baseline_p1d_sb1subt_qmle_power_estimate_contcorr_v3.fits"


def _read_txt(path: Path):
    with open(path) as f:
        names = f.readline().split()
        rows = [line.split() for line in f if line.strip()]
    return {n: np.array([float(r[i]) if r[i] != '""' else np.nan for r in rows])
            for i, n in enumerate(names)}


def build(src: Path):
    from astropy.io import fits

    d = fits.getdata(src / _P1D_FILE, "P1D_BLIND")
    p1d = np.column_stack([np.round(d["Z"], 6), d["K"], d["PSMOOTH"]])
    p1d = p1d[np.lexsort((p1d[:, 1], p1d[:, 0]))]
    if not np.all(np.isfinite(p1d)) or np.any(p1d[:, 2] <= 0):
        raise ValueError("PSMOOTH has non-finite or non-positive entries")

    beta = _read_txt(src / "fig_14_beta.txt")
    ar = _read_txt(src / "fig_15_arinyo_params.txt")
    if not np.allclose(beta["z"], ar["z"]):
        raise ValueError("beta and Arinyo tables are on different redshift grids")
    params = np.column_stack([np.round(ar["z"], 6), beta["beta_base"], ar["q1"], ar["Av"],
                              ar["bv"], ar["cv"]])
    return p1d, params


def write(out: Path, p1d, params):
    out.mkdir(parents=True, exist_ok=True)
    src = "DESI DR1 P1D, Karacayli+2025 arXiv:2505.07974, doi:10.5281/zenodo.16943723"
    np.savetxt(out / "dr1_p1d_smooth.csv", p1d, delimiter=",", fmt=("%.1f", "%.8g", "%.8g"),
               header=f"{src}; {_P1D_FILE} P1D_BLIND PSMOOTH\nz,k_skm,p1d_kms", comments="# ")
    np.savetxt(out / "dr1_lya_flux_params.csv", params, delimiter=",",
               fmt=("%.1f",) + ("%.8g",) * 5,
               header=f"{src}; fig_14_beta.txt (baseline), fig_15_arinyo_params.txt\n"
                      "z,beta_F,q1,A_v,b_v,c_v", comments="# ")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=_SRC)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("SCRATCH", Path.home() / "scratch"))
                    / "lya_p1d_check")
    a = ap.parse_args()
    if a.check == a.install:
        ap.error("pass exactly one of --check / --install")
    p1d, params = build(a.src)
    out = _INSTALL if a.install else a.out_dir
    write(out, p1d, params)
    zs = np.unique(p1d[:, 0])
    print(f"P1D: {len(zs)} redshifts {zs.min()}-{zs.max()}, {len(p1d)} rows; params: {len(params)} rows")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
