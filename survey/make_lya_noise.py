#!/usr/bin/env python
"""Vendor the DR1 Lya forest pixel-noise distribution as per-redshift histograms.

WHAT IT IS FOR
--------------
The Lya forest's BAO information is set by its noise power relative to the flux
power. Following McDonald & Eisenstein 2007 (Sec. 2), a sightline i with white
pixel noise of power P_N,i contributes to the effective sightline density

    n_eff(z) = (1/A) sum_i  P_1D(k_par, z) / (P_1D(k_par, z) + P_N,i(z))

and the 3D noise power is P_1D / n_eff (aliasing) -- so the forecast needs, per
absorber redshift, the distribution of P_N over sightlines and the footprint
area. Both are survey design and instrument properties: nothing here is a DESI
clustering or BAO result.

As in make_fkp_moments.py, the integrand depends on a sightline only through its
P_N, so binning sightline segments by log10(P_N) and carrying the summed coverage
per bin makes n_eff an exact-up-to-binning sum for ANY P_1D, chosen downstream.

HOW P_N IS RECOVERED
--------------------
The public deltas (DESI DR1 VAC lya-deltas v1.0, delta-lya-0-0) store per-pixel
picca weights w = 1 / (eta * sigma2_pipe + var_lss), with eta(lambda) and
var_lss(lambda) fitted per wavelength node (Log/delta_attributes.fits.gz,
VAR_FUNC) and the fudge term zero in this run. The pixel noise variance is then

    sigma2_N = eta * sigma2_pipe = 1 / w - var_lss(lambda)

which is the measured instrumental noise including the pipeline-variance
correction eta, in units of (delta_F)^2 per 0.8 A pixel. Within a redshift bin a
sightline's segment has noise power

    P_N = dlambda / mean_valid(1 / sigma2_N)        [A, observed frame]

(the inverse-variance mean: the per-pixel variance of an inverse-variance
weighted estimate). Its coverage is n_valid / n_grid, the fraction of the bin's
wavelength grid the forest supplies after masks (DLA, BAL, sky lines) and the
forest's own rest-frame window, so partial segments count fractionally.

REGION B
--------
DESI also uses a second stretch of each spectrum, region B (rest frame
920-1020 A, delta-lyb-0-0; quasars at z > ~2.6), in Lya(A) x Lya(B) and
Lya(B) x QSO. A region-B pixel at observed lambda carries Lya absorption at
z = lambda/1215.67 - 1, the same absorbers region A sees, plus Lyb absorption
from higher-redshift gas that is uncorrelated with them. Its picca weight is
1 / (eta_B sigma2_pipe + var_lss_B), with var_lss_B containing both. For the Lya
signal everything except the Lya forest's own variance is noise, so `--region B`
uses

    sigma2_N,B = 1 / w - var_lss_A(lambda)

with var_lss_A from region A's delta_attributes at the same wavelength. The Lyb
part is treated as white noise.

P_N is kept in observed-frame Angstrom so the table is cosmology-independent; the
forecast converts with dr = c dlambda / (lambda H(z)) at its own cosmology.

AREA
----
Sightline density needs the footprint area. `area_deg2` is DESI's stated DR1
dark-time footprint, "more than 9 500 square degrees ... where quasars are
observed" (DESI 2024 IV, arXiv:2404.03001, footnote 1): a survey-design number.
As a cross-check the table also records the occupied-cell area of the forests on
an equal-area (RA, sin Dec) grid over a sweep of cell sizes. It has no plateau:
large cells overcount DR1's ragged edges and cells holding a few forests
undercount Poisson holes. At 0.125-0.25 deg2 (5-10 forests per cell) it gives
9 700-10 200 deg2, consistent with the stated area. Picca stores RA/DEC in radians.

The density is treated as uniform over that area. It is not (pass count varies
across DR1), and in the noise-dominated regime the Fisher information goes as the
area integral of n_eff^2, so a uniform mean underestimates it (Jensen). The
forecast should either carry that correction or bin the sky.

Usage (from survey/, emulator env):
    python make_lya_noise.py --check            # build into --out-dir, print summary
    python make_lya_noise.py --install          # -> data/dr1/lya/
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from astropy.io import fits

_SRC = {"A": Path.home() / "data" / "desi" / "lya_dr1" / "delta-lya-0-0",
        "B": Path.home() / "data" / "desi" / "lya_dr1" / "delta-lyb-0-0"}
_OUT_NAME = {"A": "Lya_QSO_forest_noise.npz", "B": "Lya_QSO_forest_noise_regionB.npz"}
_INSTALL = Path(__file__).resolve().parents[1] / "src" / "tracer_forecast_emulator" / "data" / "dr1" / "lya"
_LYA_REST = 1215.67

# Absorber-redshift bins. The forest window is 3600-5772 A observed, z 1.961-3.748.
_Z_EDGES = np.round(np.arange(1.95, 3.80 + 1e-9, 0.05), 3)
# log10(P_N / A) bins; 0.005 dex keeps the binning error far below a percent.
_LOGPN_EDGES = np.linspace(-3.0, 4.0, 1401)
# DESI's stated DR1 dark-time footprint (DESI 2024 IV, footnote 1).
_AREA_DESI_DR1_DEG2 = 9500.0
# Equal-area cell sizes (deg^2) for the occupied-cell cross-check.
_AREA_CELLS_DEG2 = (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625)


def _var_func(src: Path):
    vf = fits.getdata(src / "Log" / "delta_attributes.fits.gz", "VAR_FUNC")
    if np.any(vf["FUDGE"] != 0):
        raise ValueError("delta_attributes has a nonzero FUDGE term; 1/w - var_lss would "
                         "not isolate the pixel noise")
    return np.asarray(vf["LOGLAM"], float), np.asarray(vf["ETA"], float), np.asarray(vf["VAR_LSS"], float)


def _one_file(args):
    path, loglam_nodes, var_lss_nodes = args
    with fits.open(path) as h:
        lam = np.asarray(h["LAMBDA"].data, float)
        meta = h["METADATA"].data
        w = np.asarray(h["WEIGHT"].data, float)
    dlam = float(np.median(np.diff(lam)))
    var_lss = np.interp(np.log10(lam), loglam_nodes, var_lss_nodes)
    z_pix = lam / _LYA_REST - 1.0
    zbin = np.digitize(z_pix, _Z_EDGES) - 1
    nz = len(_Z_EDGES) - 1
    in_range = (zbin >= 0) & (zbin < nz)
    n_grid = np.bincount(zbin[in_range], minlength=nz).astype(float)

    hist = np.zeros((nz, len(_LOGPN_EDGES) - 1))
    n_seg = np.zeros(nz)
    n_valid_pix = 0
    n_nonpos = 0
    for i in range(w.shape[0]):
        valid = (w[i] > 0) & in_range
        if not valid.any():
            continue
        s2 = 1.0 / w[i, valid] - var_lss[valid]
        bad = s2 <= 0
        n_nonpos += int(bad.sum())
        n_valid_pix += int(valid.sum())
        zb = zbin[valid][~bad]
        inv = 1.0 / s2[~bad]
        cnt = np.bincount(zb, minlength=nz).astype(float)
        sum_inv = np.bincount(zb, weights=inv, minlength=nz)
        has = cnt > 0
        p_n = dlam * cnt[has] / sum_inv[has]
        cov = cnt[has] / n_grid[has]
        j = np.clip(np.digitize(np.log10(p_n), _LOGPN_EDGES) - 1, 0, len(_LOGPN_EDGES) - 2)
        np.add.at(hist, (np.nonzero(has)[0], j), cov)
        n_seg[has] += 1
    return dict(hist=hist, n_seg=n_seg, n_forest=int(w.shape[0]), n_valid_pix=n_valid_pix,
                n_nonpos=n_nonpos, ra=np.asarray(meta["RA"], float), dec=np.asarray(meta["DEC"], float),
                zq=np.asarray(meta["Z"], float), meansnr=np.asarray(meta["MEANSNR"], float), dlam=dlam)


def _area_deg2(ra_rad, dec_rad, cell_deg2):
    """Occupied-cell area on an equal-area (RA, sin Dec) grid with cells of ~cell_deg2."""
    sky = 4 * np.pi * (180 / np.pi) ** 2
    n_cells = int(round(sky / cell_deg2))
    n_dec = int(round(np.sqrt(n_cells / 2)))
    n_ra = 2 * n_dec
    i = np.clip(((ra_rad % (2 * np.pi)) / (2 * np.pi) * n_ra).astype(int), 0, n_ra - 1)
    j = np.clip(((np.sin(dec_rad) + 1) / 2 * n_dec).astype(int), 0, n_dec - 1)
    return len(np.unique(i * n_dec + j)) * sky / (n_ra * n_dec)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(src: Path, workers: int, region: str = "A", src_a: Path = _SRC["A"]):
    loglam_nodes, eta_nodes, var_lss_nodes = _var_func(src)
    sub_loglam, sub_var_lss = loglam_nodes, var_lss_nodes
    if region == "B":
        # Region B's own VAR_FUNC is still checked (its weights carry it), but the
        # variance subtracted is the Lya forest's, from region A.
        sub_loglam, _, sub_var_lss = _var_func(src_a)
    files = sorted(glob.glob(str(src / "Delta" / "delta-*.fits.gz")))
    if not files:
        raise FileNotFoundError(f"no delta files under {src / 'Delta'}")
    nz = len(_Z_EDGES) - 1
    hist = np.zeros((nz, len(_LOGPN_EDGES) - 1))
    n_seg = np.zeros(nz)
    tot = dict(n_forest=0, n_valid_pix=0, n_nonpos=0)
    ra, dec, zq, snr, dlams = [], [], [], [], set()
    with Pool(workers, maxtasksperchild=50) as pool:
        for r in pool.imap(_one_file, [(f, sub_loglam, sub_var_lss) for f in files],
                                     chunksize=4):
            hist += r["hist"]
            n_seg += r["n_seg"]
            for k in tot:
                tot[k] += r[k]
            ra.append(r["ra"]); dec.append(r["dec"]); zq.append(r["zq"]); snr.append(r["meansnr"])
            dlams.add(round(r["dlam"], 6))
    if len(dlams) != 1:
        raise ValueError(f"delta files disagree on the pixel width: {sorted(dlams)}")
    ra, dec, zq, snr = (np.concatenate(a) for a in (ra, dec, zq, snr))
    cell_areas = np.array([_area_deg2(ra, dec, c) for c in _AREA_CELLS_DEG2])
    out = dict(
        z_edges=_Z_EDGES, logpn_edges=_LOGPN_EDGES, coverage_hist=hist, n_segments=n_seg,
        n_forests=np.int64(tot["n_forest"]), n_valid_pixels=np.int64(tot["n_valid_pix"]),
        n_nonpositive_noise_pixels=np.int64(tot["n_nonpos"]), dlambda_A=np.float64(dlams.pop()),
        area_deg2=np.float64(_AREA_DESI_DR1_DEG2),
        area_check_cells_deg2=np.array(_AREA_CELLS_DEG2), area_check_occupied_deg2=cell_areas,
        zq_edges=np.round(np.arange(2.0, 4.6 + 1e-9, 0.1), 2),
        zq_counts=np.histogram(zq, bins=np.round(np.arange(2.0, 4.6 + 1e-9, 0.1), 2))[0],
        meansnr_percentiles=np.percentile(snr, [10, 25, 50, 75, 90]),
        var_func_loglam=loglam_nodes, var_func_eta=eta_nodes, var_func_var_lss=var_lss_nodes,
        source=np.str_(f"DESI DR1 VAC lya-deltas v1.0, {src.name} "
                       f"(https://data.desi.lbl.gov/public/dr1/vac/dr1/lya-deltas/v1.0/{src.name}/)"),
        delta_attributes_sha256=np.str_(_sha256(src / "Log" / "delta_attributes.fits.gz")),
    )
    if region == "B":
        out.update(region=np.str_("B"),
                   noise_definition=np.str_("1/w - var_lss_A(lambda): Lyb absorption counted as noise"),
                   var_lss_subtracted_from=np.str_(f"{src_a.name} VAR_FUNC"),
                   delta_attributes_A_sha256=np.str_(_sha256(src_a / "Log" / "delta_attributes.fits.gz")))
    return out


def summarize(d) -> str:
    z = 0.5 * (d["z_edges"][1:] + d["z_edges"][:-1])
    pn = 10 ** (0.5 * (d["logpn_edges"][1:] + d["logpn_edges"][:-1]))
    cov = d["coverage_hist"].sum(1)
    lines = [f"forests {int(d['n_forests']):,}  valid pixels {int(d['n_valid_pixels']):,}  "
             f"nonpositive-noise pixels {int(d['n_nonpositive_noise_pixels']):,}  dlambda {float(d['dlambda_A'])} A",
             f"area {float(d['area_deg2']):,.0f} deg2 (DESI 2024 IV); occupied-cell check: "
             + ", ".join(f"{a:,.0f} ({c} deg2 cells)"
                         for a, c in zip(d["area_check_occupied_deg2"], d["area_check_cells_deg2"])),
             "MEANSNR p10/25/50/75/90: " + " ".join(f"{v:.2f}" for v in d["meansnr_percentiles"]),
             f"{'z':>5} {'segments':>9} {'coverage':>10} {'median P_N [A]':>15}"]
    for k in range(len(z)):
        if cov[k] <= 0:
            continue
        c = np.cumsum(d["coverage_hist"][k]) / cov[k]
        med = pn[np.searchsorted(c, 0.5)]
        lines.append(f"{z[k]:5.3f} {int(d['n_segments'][k]):9d} {cov[k]:10.0f} {med:15.3f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", choices=("A", "B"), default="A",
                    help="forest region: A (1040-1205 A rest) or B (920-1020 A rest)")
    ap.add_argument("--src", type=Path, default=None, help="deltas directory (default per region)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--check", action="store_true", help="build into --out-dir and print a summary")
    ap.add_argument("--install", action="store_true", help=f"write to {_INSTALL}")
    ap.add_argument("--out-dir", type=Path, default=Path(os.environ.get("SCRATCH", Path.home() / "scratch"))
                    / "lya_noise_check")
    a = ap.parse_args()
    if a.check == a.install:
        ap.error("pass exactly one of --check / --install")
    d = build(a.src or _SRC[a.region], a.workers, region=a.region)
    out = _INSTALL if a.install else a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    p = out / _OUT_NAME[a.region]
    np.savez_compressed(p, **d)
    print(summarize(d))
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
