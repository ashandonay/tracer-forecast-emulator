#!/usr/bin/env python
"""Vendor the FKP normalisation moments as per-tracer NX histograms (S121-bao).

WHY THIS EXISTS
---------------
`gaussian_xi_multipole_cov` normalises the Grieb ξ-covariance with the four FKP
integrals I_22, I_44, I_34, I_24. It computes them as a SLICE SUM,
`sum_i V_i n_i^a w_i^b` with `n_i` a per-slice mean density -- but the integrals
want `int dV n^a`, and `<n>^a != <n^a>`. By Jensen that biases every moment low,
worse for higher `a` and for a patchier selection function (S121). Measured
against the randoms: QSO 1.011, LRG 1.020, BGS 1.028, **ELG2 1.291** on I_22 --
the ordering is fibre-assignment completeness, not anything about the tables.

S121 fixed this for shapefit by sourcing the moments from thecov's geometry, and
deliberately did NOT wire it into `config_space` because it moves the BAO
emulator's labels. Measured 2026-08-25, at the fiducial: BGS +1.48%,
LRG1/LRG2 +1.0-1.4%, QSO +0.57%, **ELG2 +13.3-14.1%** on sigma.

WHY A HISTOGRAM AND NOT thecov
------------------------------
`SurveyGeometry.I(ij)` is `alpha * sum_randoms NZ^(i-1) WEIGHT_FKP^j WEIGHT` --
a catalogue reduction that never touches `WinKernel`. Going through
`windowed_cov._load_geometry` loads a 16-590 MB kernel pickle to obtain one
float (`g.alpha`), and thecov's kernels do not exist for LRG3_ELG1 and never
will on the BAO grid. So this reduces the randoms directly.

The integrand depends on a random ONLY through its NX:

    I_ij(n) = alpha * sum_obj  (NX*n)^(i-1) * [1/(1 + NX*n*P0)]^j * WEIGHT

so binning objects by NX and carrying `sum(WEIGHT)` per bin makes I_ij(n) an
exact-up-to-binning sum over ~2000 bins -- microseconds at runtime, no randoms
read, and it keeps the N_tracers dependence that matters for the emulator
(freezing w_fkp would make the moments N-independent by construction, the trap
`thecov_kernels._load_randoms` documents). Same trick as `_NX_HIST_BINS` in
windowed_cov.py. `--check` reports the binning error against the direct sum.

THE COMBINED BIN
----------------
For LRG3_ELG1 the catalogue's `NX` is each object's PARENT-sample density, while
the covariance needs the TOTAL (S85's mixed-bin trap). Measured:
`<nbar_total>/<NX from randoms> = 1.9997`, so using NX raw inflates I_24 by 4.25x
and is an ARTEFACT, not a correction.

Two things are therefore done for this bin, and only this bin:

  * the density is INVERTED out of DESI's own FKP weight, n = (1/w_FKP - 1)/P0
    (S117, the convention `thecov_kernels` has used since S100). A `WEIGHT_RF`
    reconstruction -- each parent's NX(z) profile, every object assigned
    `NX_own + NX_other(z)` -- stood here from 2026-08-25 and is SUPERSEDED: it
    modelled a quantity DESI already publishes. See `_total_density_combined`.
  * the per-parent linear bias is DIVIDED OUT of `WEIGHT` (S118/S119). The
    combined catalogue carries it per Valcin+ 2508.05467 Eq 4.14, so without
    this `alpha * sum_R W` is a bias-weighted sum rather than a galaxy count and
    every moment inherits the factor. See `_debias`.

`WEIGHT_RF` is still read -- it is how the parents are split for the de-biasing
-- but no longer to build a density. Validated per slice against `nbar_total` in
`LRG3_ELG1_desi_nx.csv`, which is the authoritative total.

Usage (from bao/, emulator env):
    python make_fkp_moments.py --tracers LRG2 --check
    python make_fkp_moments.py --install          # all six -> data/dr1/fkp_moments/
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_LSS = Path.home() / "data" / "desi" / "lss_dr1"
_NBINS = 2000
_ZPROFILE_BINS = 200

# Valcin et al. 2508.05467 Eq 4.14: the COMBINED catalogue's WEIGHT carries the
# linear bias, W_t = b_t * w_t * w_FKPeff, which the single-parent catalogues do
# not. Measured against the parents by TARGETID (S118): LRG rows x1.9900,
# ELG rows x1.6207 = 1.2 x 1.3506, the latter including Eq 4.14c's
# data-to-random renormalisation on ELG RANDOMS. Dividing by b_t alone therefore
# removes the bias and KEEPS the renormalisation, which is what we want -- the
# renormalisation is part of making the randoms represent the combined selection.
B_PARENT = {"LRG": 2.0, "ELG": 1.2}

# (parent catalogue stem, zmin, zmax) per BAO bin -- config_space._BUNDLES.
SAMPLES = {
    "BGS":       ("BGS_BRIGHT-21.5", 0.1, 0.4),
    "LRG1":      ("LRG", 0.4, 0.6),
    "LRG2":      ("LRG", 0.6, 0.8),
    "LRG3_ELG1": ("LRG+ELG_LOPnotqso", 0.8, 1.1),
    "ELG2":      ("ELG_LOPnotqso", 1.1, 1.6),
    "QSO":       ("QSO", 0.8, 2.1),
}


def moments_dir() -> Path:
    from util import reference_table_path
    return Path(reference_table_path("dr1", "desi_data.csv")).parent / "fkp_moments"


def _read_randoms(stem: str, zmin: float, zmax: float, want_rf: bool):
    """(NX, WEIGHT, Z, WEIGHT_RF|None) for the in-bin randoms, all four files."""
    import fitsio
    cols = ["Z", "WEIGHT", "NX"] + (["WEIGHT_RF", "WEIGHT_FKP"] if want_rf else [])
    out = {c: [] for c in cols}
    for cap in ("NGC", "SGC"):
        for i in (0, 1):
            p = _LSS / f"{stem}_{cap}_{i}_clustering.ran.fits"
            if not p.exists():
                raise FileNotFoundError(p)
            print(f"  reading {p.name} ({p.stat().st_size / 1e9:.1f} GB) ...", flush=True)
            d = fitsio.read(str(p), columns=cols)
            m = (d["Z"] > zmin) & (d["Z"] < zmax)
            for c in cols:
                out[c].append(d[c][m])
    r = {c: np.concatenate(v).astype("f8") for c, v in out.items()}
    print(f"  in-bin randoms: {r['Z'].size:,}", flush=True)
    return r


def _debias(w, rf):
    """WEIGHT with the per-parent linear bias divided out (combined bins only).

    WEIGHT_RF is finite for ELG rows and NaN for LRG rows -- the same split
    `_total_density_combined` used before S117.
    """
    return w / np.where(np.isfinite(rf), B_PARENT["ELG"], B_PARENT["LRG"])


def _alpha(stem: str, zmin: float, zmax: float, w_ran_sum: float,
           debias: bool = False) -> float:
    """sum(data WEIGHT) / sum(randoms WEIGHT), over the same bin.

    `debias` divides BOTH sides by the per-parent bias, so alpha stays the
    data-to-randoms ratio of the SAME quantity. S118: without it alpha*sum_R W
    is a bias-weighted sum rather than a galaxy count, and the I integrals
    inherit that -- alpha*sumW / sum(n_i V_i) = 1.496 against LRG2's 0.990.
    """
    import fitsio
    tot = 0.0
    cols = ["Z", "WEIGHT"] + (["WEIGHT_RF"] if debias else [])
    for cap in ("NGC", "SGC"):
        p = _LSS / f"{stem}_{cap}_clustering.dat.fits"
        d = fitsio.read(str(p), columns=cols)
        m = (d["Z"] > zmin) & (d["Z"] < zmax)
        w = np.asarray(d["WEIGHT"][m], dtype="f8")
        tot += float(_debias(w, np.asarray(d["WEIGHT_RF"][m], dtype="f8")).sum()
                     if debias else w.sum())
    a = tot / w_ran_sum
    print(f"  alpha = {tot:,.0f} / {w_ran_sum:,.0f} = {a:.6f}", flush=True)
    return a


def _total_density_combined(r, p0) -> np.ndarray:
    """The sample's TOTAL density for a two-parent catalogue, inverted out of
    DESI's OWN FKP weight.

    `NX` is each object's PARENT density -- verified directly: a TARGETID match
    against the standalone LRG and ELG_LOPnotqso randoms finds it identical in
    100.00% of rows, while `WEIGHT_FKP` is identical in 0.00% (S116). So the
    combined total is a quantity the file never stores. But

        w_FKP = 1 / (1 + n P0)   BY DEFINITION   =>   n = (1/w_FKP - 1) / P0

    returns exactly the density DESI weighted with, whatever it is and however
    it was constructed -- here the bias-weighted effective density of Valcin et
    al. 2508.05467 Eq 4.11-4.13. No reconstruction, no parent profiles, nothing
    modelled.

    SUPERSEDES the WEIGHT_RF reconstruction that stood here from 2026-08-25
    (`NX_own(x) + <NX_other>(z)`). `thecov_kernels.py` moved to this inversion
    the NEXT DAY and this file was never revisited, so the config path and the
    windowed Fourier path described the same bin two different ways for no
    reason other than ordering. Cost of that difference, measured in S116: the
    moments ran 1.448x the slice sum under the reconstruction against 1.401x
    here, i.e. the reconstruction contributed 3.3% of a 45% gap and the rest is
    the combined-vs-parent density factor 1.907 that S100 established.

    The two paths now use one convention. S118 then explained the residual (a
    bias-weight double count -- see `_debias`) and S119 lifted
    `_S121_COMBINED_BINS` entirely, so this bin is no longer gated and all six
    reproduce thecov's `SurveyGeometry.I()` to 1.0000 on all four integrals.
    """
    nz = (1.0 / r["WEIGHT_FKP"] - 1.0) / float(p0)
    rf = r.get("WEIGHT_RF")
    if rf is not None:
        is_elg = np.isfinite(rf)
        print(f"  parent split: ELG {is_elg.sum():,}  LRG {(~is_elg).sum():,}",
              flush=True)
    print(f"  density from WEIGHT_FKP, not NX "
          f"(x{np.mean(nz) / np.mean(r['NX']):.3f})", flush=True)
    return nz


def _validate_combined(tracer, z, w, nx_tot):
    """`w` here must be WEIGHT*WEIGHT_FKP, matching make_desi_nx.py:199."""
    """Per-slice weighted mean of the reconstructed total vs `nbar_total`."""
    import pandas as pd
    from util import nz_slices_path
    tab = pd.read_csv(nz_slices_path(f"{tracer}_desi_nx.csv", "dr1"))
    edges = np.append(tab["zlow"].to_numpy(), tab["zhigh"].to_numpy()[-1])
    idx = np.clip(np.digitize(z, edges) - 1, 0, len(tab) - 1)
    num = np.bincount(idx, weights=nx_tot * w, minlength=len(tab))
    den = np.bincount(idx, weights=w, minlength=len(tab))
    got = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    ref = tab["nbar_total"].to_numpy()
    ok = den > 0
    sig = got[ok] / ref[ok] - 1.0
    dev = np.abs(sig)
    print(f"  reconstructed total vs nbar_total: median {np.median(sig):+.3%}  "
          f"max|dev| {dev.max():.3%}  ({ok.sum()}/{len(tab)} slices)", flush=True)
    return float(np.median(dev)), float(dev.max())


def build(tracer: str, check: bool = False):
    stem, zmin, zmax = SAMPLES[tracer]
    from fkp_analytic_cov import fkp_p0_for
    p0 = float(fkp_p0_for(tracer))
    combined = tracer == "LRG3_ELG1"
    print(f"\n=== {tracer} (parent {stem}, {zmin}<z<{zmax}, P0={p0:.0f}) ===", flush=True)

    r = _read_randoms(stem, zmin, zmax, want_rf=combined)
    # S118: the combined catalogue's WEIGHT carries b_t, so the randoms sum and
    # alpha's data sum must BOTH have it removed or the moments come out
    # bias-weighted. Single-parent bins are untouched.
    w_ran = _debias(r["WEIGHT"], r["WEIGHT_RF"]) if combined else r["WEIGHT"]
    alpha = _alpha(stem, zmin, zmax, float(w_ran.sum()), debias=combined)
    nx = _total_density_combined(r, p0) if combined else r["NX"]
    med = mx = 0.0
    if combined:
        med, mx = _validate_combined(
            tracer, r["Z"], r["WEIGHT"] * r["WEIGHT_FKP"], nx)

    w = w_ran
    lo, hi = float(nx.min()), float(nx.max())
    edges = np.linspace(lo, hi, _NBINS + 1)
    idx = np.clip(np.digitize(nx, edges) - 1, 0, _NBINS - 1)
    # Carry the WEIGHT-weighted MEAN NX per bin, not the bin centre: the bin's
    # own first moment is what the integrand wants, and it makes the histogram
    # exact whenever NX is constant within a bin (single-slice tracers) instead
    # of merely close.
    wsum = np.bincount(idx, weights=w, minlength=_NBINS)
    nxsum = np.bincount(idx, weights=nx * w, minlength=_NBINS)
    keep = wsum > 0
    nx_b = (nxsum[keep] / wsum[keep])
    w_b = wsum[keep]
    print(f"  histogram: {keep.sum()} occupied bins of {_NBINS}", flush=True)

    if check:
        for n in (0.35, 1.0, 1.6):
            exact = _I_direct(nx, w, alpha, p0, n)
            approx = I_from_hist(nx_b, w_b, alpha, p0, n)
            dev = max(abs(a / e - 1.0) for a, e in zip(approx, exact))
            print(f"  n={n:.2f}  binning error vs direct sum: {dev:.3e}", flush=True)

    # PER-SLICE histograms, for the Fourier path's band-averaged FKP weight.
    # `core._fkp_band_weight_sq` evaluates <(nP/(1+nP))^2> at the slice MEAN
    # density -- f(<n>) where the integral wants <f(n)>, the same Jensen
    # approximation S121 fixes for the config path's I integrals. Restoring it
    # needs the NX distribution WITHIN each slice, on the slice edges the
    # pipeline actually uses.
    sl_nx, sl_w, sl_off = _per_slice_hist(tracer, r["Z"], nx, w)

    return dict(nx=nx_b, wsum=w_b, alpha=alpha, p0=p0, tracer=tracer,
                zmin=zmin, zmax=zmax, n_randoms=nx.size,
                combined_med_dev=med, combined_max_dev=mx,
                slice_nx=sl_nx, slice_wsum=sl_w, slice_offsets=sl_off)


_SLICE_BINS = 200


def _per_slice_hist(tracer, z, nx, w):
    """Ragged per-slice (NX, sum WEIGHT) histograms, flattened with offsets.

    Slice edges come from `core._load_nz_slice_fractions`, so the arrays line up
    element-wise with the `nbar_slice` the Fourier path builds -- the shape check
    in `config_space._nz_slices_nx` is the guard if that ever drifts.
    """
    import core
    _, z_edges, _, _ = core._load_nz_slice_fractions(tracer, data_release="dr1")
    edges = np.append(z_edges[:, 0], z_edges[-1, 1])
    idx = np.digitize(z, edges) - 1
    nx_out, w_out, offs = [], [], [0]
    for i in range(len(edges) - 1):
        m = idx == i
        if not m.any():
            offs.append(offs[-1]); continue
        nxi, wi = nx[m], w[m]
        e = np.linspace(nxi.min(), nxi.max(), _SLICE_BINS + 1)
        j = np.clip(np.digitize(nxi, e) - 1, 0, _SLICE_BINS - 1)
        ws = np.bincount(j, weights=wi, minlength=_SLICE_BINS)
        ns = np.bincount(j, weights=nxi * wi, minlength=_SLICE_BINS)
        keep = ws > 0
        nx_out.append(ns[keep] / ws[keep]); w_out.append(ws[keep])
        offs.append(offs[-1] + int(keep.sum()))
    print(f"  per-slice: {len(edges) - 1} slices, "
          f"{offs[-1]} occupied bins total", flush=True)
    return (np.concatenate(nx_out) if nx_out else np.zeros(0),
            np.concatenate(w_out) if w_out else np.zeros(0),
            np.array(offs, dtype=np.int64))


def _I_direct(nx, w, alpha, p0, n_factor):
    nz = nx * float(n_factor)
    wf = 1.0 / (1.0 + nz * p0)
    return tuple(float(alpha * np.sum(nz ** (int(ij[0]) - 1) * wf ** int(ij[1]) * w))
                 for ij in ("22", "44", "34", "24"))


def I_from_hist(nx_b, w_b, alpha, p0, n_factor):
    """(I22, I44, I34, I24) at `n_factor` from a vendored NX histogram."""
    nz = np.asarray(nx_b, dtype=np.float64) * float(n_factor)
    wf = 1.0 / (1.0 + nz * float(p0))
    w = np.asarray(w_b, dtype=np.float64)
    a = float(alpha)
    return (float(a * np.sum(nz * wf ** 2 * w)),          # I22 = n^1 w^2
            float(a * np.sum(nz ** 3 * wf ** 4 * w)),     # I44 = n^3 w^4
            float(a * np.sum(nz ** 2 * wf ** 4 * w)),     # I34 = n^2 w^4
            float(a * np.sum(nz * wf ** 4 * w)))          # I24 = n^1 w^4


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracers", nargs="*", default=list(SAMPLES))
    ap.add_argument("--check", action="store_true",
                    help="report the binning error against the direct randoms sum")
    ap.add_argument("--install", action="store_true",
                    help="write into data/dr1/fkp_moments/ (else a dry run)")
    a = ap.parse_args()

    out_dir = moments_dir()
    if a.install:
        out_dir.mkdir(parents=True, exist_ok=True)
    for tracer in a.tracers:
        if tracer not in SAMPLES:
            print(f"skip unknown tracer {tracer!r}", file=sys.stderr); continue
        d = build(tracer, check=a.check)
        if a.install:
            p = out_dir / f"{tracer}_fkp_moments.npz"
            np.savez(p, **d)
            print(f"  wrote {p} ({p.stat().st_size / 1e3:.1f} kB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
