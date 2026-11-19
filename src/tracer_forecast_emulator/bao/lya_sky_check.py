"""Two omitted effects in the Lya forecast, measured: sky coverage and continuum fitting.

bao/lya.py treats the DR1 sightline and quasar densities as uniform over the
footprint and keeps every k_par mode. Neither is true:

* SKY COVERAGE. DR1's pass count varies across the sky. In the noise-dominated
  regime the forest auto's information goes as the area integral of n_eff^2, so
  a uniform mean underestimates it; the cross goes roughly as n_eff * n_Q.
  `sky` bins the footprint into equal-area cells, gives each cell its own
  coverage histograms (regions A and B) and quasar counts from
  survey/make_lya_sky_segments.py, runs the Fisher per cell
  (`LyaForecast.resurvey`) and sums. Treating each cell as locally uniform is
  valid for cells larger than the modes that carry the information, so small
  cells overstate the effect (and add Poisson scatter in the counts): the cell
  sweep brackets it. The uniform reference has the same total coverage, counts
  and occupied area, so only the inhomogeneity differs.

* CONTINUUM FITTING. DESI fits each forest's continuum, which removes its mean
  and slope, i.e. the lowest k_par modes (the forest is ~400 h^-1 Mpc long at
  z ~ 2.3, so k_par below ~0.016 h/Mpc). `continuum` drops all modes with
  |k_par| < kpar_min, an upper bound on what the fit removes.

Both report sigma(alpha_par), sigma(alpha_perp), rho and the ratio
sigma(r)/sigma(1) that bedcosmo uses, against the reference forecast.

Usage (emulator env, PYTHONPATH at this tree's src/):
    python -m tracer_forecast_emulator.bao.lya_sky_check sky [--cells 64 16 4 1] [--workers 24]
    python -m tracer_forecast_emulator.bao.lya_sky_check continuum
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from tracer_forecast_emulator.bao import lya

_SKY_DEG2 = 4 * np.pi * (180 / np.pi) ** 2
_FINE_DEG2 = 0.25            # occupancy cells: 5-10 forests each (make_lya_noise.py's area check)
_SEGMENTS = Path(os.environ.get("SCRATCH", Path.home() / "scratch")) / "lya_sky" / "lya_sky_segments.npz"
_RATIOS = (0.25, 0.5, 1.0, 2.0, 4.0)


def _cell(ra, dec, n_dec):
    """Equal-area (RA, sin Dec) cell index; n_ra = 2 n_dec. Nested when n_dec divides."""
    n_ra = 2 * n_dec
    i = np.clip(((ra % (2 * np.pi)) / (2 * np.pi) * n_ra).astype(np.int64), 0, n_ra - 1)
    j = np.clip(((np.sin(dec) + 1) / 2 * n_dec).astype(np.int64), 0, n_dec - 1)
    return i, j


def _summ(s):
    return np.array([s["sigma_alpha_par"], s["sigma_alpha_perp"], s["rho"]])


def _sig_from_F(F):
    C = np.linalg.inv(F)
    sp, sq = np.sqrt(np.diag(C))
    return np.array([sp, sq, C[0, 1] / (sp * sq)])


# ------------------------------------------------------------------ sky coverage
_G = {}   # worker globals (fork)


def _patch_F(c):
    g = _G
    sl = slice(g["startA"][c], g["startA"][c + 1])
    hA = np.zeros(g["shape"])
    np.add.at(hA, (g["zA"][sl], g["pA"][sl]), g["cA"][sl])
    sl = slice(g["startB"][c], g["startB"][c + 1])
    hB = np.zeros(g["shape"])
    np.add.at(hB, (g["zB"][sl], g["pB"][sl]), g["cB"][sl])
    q = g["qcounts"][c]
    out, cache = [], None
    for fc in g["forecasts"]:
        f = fc.resurvey(hA, hB, g["area"][c], q)
        if cache is None:                      # n_eff is the same for every variant
            f.n_eff(1.0, "A"); f.n_eff(1.0, "B")
            cache = f._neff1
        f._neff1 = cache
        out.append([f.fisher(r)["F"] for r in g["ratios"]])
    return np.array(out)         # (n_variant, n_ratio, 2, 2)


def sky(cells, workers, nk, nmu, variants):
    d = np.load(_SEGMENTS)
    base = {v: lya.LyaForecast(nk=nk, nmu=nmu, **kw) for v, kw in variants.items()}
    fc0 = next(iter(base.values()))
    inp = fc0.inp
    nz, npn = inp.coverage_hist.shape
    pn_edges, z_edges = inp.logpn_edges, inp.z_edges
    qz = np.concatenate([inp.qso_z_lo, inp.qso_z_hi[-1:]])

    def pnbin(logpn):
        return np.clip(np.digitize(logpn, pn_edges) - 1, 0, npn - 1)

    # Sanity: the segments reproduce the vendored histograms.
    for reg, ref in (("A", inp.coverage_hist), ("B", inp.coverage_hist_B)):
        h = np.zeros((nz, npn))
        np.add.at(h, (d[f"zbin_{reg}"], pnbin(d[f"logpn_{reg}"])), d[f"cov_{reg}"])
        print(f"segments -> region {reg} histogram: max |rel diff| per z "
              f"{np.nanmax(np.abs(h.sum(1) / np.where(ref.sum(1) > 0, ref.sum(1), np.nan) - 1)):.1e}")

    rows = []
    for cell_deg2 in cells:
        n_dec = int(round(np.sqrt(_SKY_DEG2 / (2 * cell_deg2))))
        m = max(1, int(round(np.sqrt(cell_deg2 / _FINE_DEG2))))
        nf = n_dec * m
        fine_area = _SKY_DEG2 / (2 * nf * nf)
        # Occupied area per coarse cell from fine cells holding a forest or a quasar tracer.
        ra_all = np.concatenate([d["ra_A"], d["qso_ra"]])
        dec_all = np.concatenate([d["dec_A"], d["qso_dec"]])
        fi, fj = _cell(ra_all.astype(float), dec_all.astype(float), nf)
        occ = np.unique(fi * nf + fj)
        ci, cj = (occ // nf) // m, (occ % nf) // m
        cid_occ = ci * n_dec + cj
        cells_u, n_occ = np.unique(cid_occ, return_counts=True)
        area = n_occ * fine_area

        def cid(ra, dec):
            i, j = _cell(ra.astype(float), dec.astype(float), n_dec)
            key = i * n_dec + j
            k = np.clip(np.searchsorted(cells_u, key), 0, len(cells_u) - 1)
            if not np.all(cells_u[k] == key):
                raise ValueError("an object falls in a cell with no occupied area")
            return k

        g = dict(shape=(nz, npn), area=area, forecasts=list(base.values()), ratios=_RATIOS)
        for reg in ("A", "B"):
            c = cid(d[f"ra_{reg}"], d[f"dec_{reg}"])
            order = np.argsort(c, kind="stable")
            g[f"z{reg}"] = d[f"zbin_{reg}"][order]
            g[f"p{reg}"] = pnbin(d[f"logpn_{reg}"][order])
            g[f"c{reg}"] = d[f"cov_{reg}"][order]
            g[f"start{reg}"] = np.searchsorted(c[order], np.arange(len(cells_u) + 1))
        cq = cid(d["qso_ra"], d["qso_dec"])
        qc = np.zeros((len(cells_u), len(qz) - 1))
        zi = np.clip(np.digitize(d["qso_z"], qz) - 1, 0, len(qz) - 2)
        np.add.at(qc, (cq, zi), 1.0)
        g["qcounts"] = qc
        _G.clear(); _G.update(g)
        print(f"cells {cell_deg2:>5} deg2: {len(cells_u)} patches set up", flush=True)

        t = time.time()
        with get_context("fork").Pool(workers) as pool:
            Fs = np.array(pool.map(_patch_F, range(len(cells_u)), chunksize=4))
        F_sky = Fs.sum(0)                                   # (variant, ratio, 2, 2)
        # Uniform reference with the same totals and occupied area.
        tot_area = area.sum()
        for v, (name, fc) in enumerate(base.items()):
            uni = fc.resurvey(inp.coverage_hist, inp.coverage_hist_B, tot_area, qc.sum(0))
            for r_i, r in enumerate(_RATIOS):
                s_u = _sig_from_F(uni.fisher(r)["F"])
                s_s = _sig_from_F(F_sky[v, r_i])
                rows.append((cell_deg2, name, r, len(cells_u), tot_area, s_u, s_s))
        n_forest_cell = d["ra_A"].size / max(len(cells_u), 1)
        print(f"cells {cell_deg2:>5} deg2: {len(cells_u)} occupied, area {tot_area:,.0f} deg2, "
              f"~{n_forest_cell:.0f} region-A segments per cell, {time.time() - t:.0f} s", flush=True)
    return rows


def report_sky(rows):
    print("\nsky-binned / uniform, same totals and occupied area")
    print(f"{'cell':>6} {'spectra':>8} {'r':>5} {'s_par':>7} {'s_perp':>7} {'d_rho':>7}"
          f"  | ratio s(r)/s(1): uniform par/perp -> sky par/perp")
    nom = {(c, n): (u, s) for c, n, r, _, _, u, s in rows if r == 1.0}
    for c, n, r, _, _, u, s in rows:
        u1, s1 = nom[(c, n)]
        print(f"{c:>6} {n:>8} {r:>5} {s[0] / u[0]:7.3f} {s[1] / u[1]:7.3f} {s[2] - u[2]:+7.4f}"
              f"  | {u[0] / u1[0]:.3f}/{u[1] / u1[1]:.3f} -> {s[0] / s1[0]:.3f}/{s[1] / s1[1]:.3f}")


# DESI 2024 IV Table 5 posterior sigma(alpha_par), sigma(alpha_perp) (68% half-widths):
# a diagnostic to compare against, never a target or an input.
DESI_DR1_SIGMA = {"combined": (0.020, 0.024), "auto": (0.0305, 0.0365), "cross": (0.0245, 0.030)}


def report_absolute(rows, variants, nk, nmu):
    """Nominal sky-binned sigma against DESI DR1, on the default (k, mu) grid.

    The sky sum runs on the check grid. Its sky/uniform factor (good to ~0.5%
    across grids) is applied to the default-grid forecast with the same options
    (HCD term, k_par cut) and the vendored footprint.
    """
    print("\nnominal N, sky-binned, default grid: sigma(alpha_par/perp), rho, model/DESI DR1")
    for name, kw in variants.items():
        full = lya.LyaForecast(**kw).sigmas()
        base = np.array([full["sigma_alpha_par"], full["sigma_alpha_perp"]])
        d = DESI_DR1_SIGMA[name]
        for c, n, r, _, _, u, s in rows:
            if n != name or r != 1.0:
                continue
            s_full = base * np.array(s[:2]) / np.array(u[:2])
            print(f"{c:>6} {name:>8}  {s_full[0]:.4f}/{s_full[1]:.4f}  rho {s[2]:+.3f}"
                  f"  model/DESI {s_full[0] / d[0]:.2f}/{s_full[1] / d[1]:.2f}", flush=True)


# ------------------------------------------------------------------ exact projection
_DELTAS = {"A": Path.home() / "data" / "desi" / "lya_dr1" / "delta-lya-0-0",
           "B": Path.home() / "data" / "desi" / "lya_dr1" / "delta-lyb-0-0"}
_KPAR = np.array([0.005, 0.0075, 0.01, 0.0125, 0.016, 0.02, 0.025, 0.03, 0.04, 0.05, 0.07, 0.1, 0.15])
# picca_cf / picca_xcf defaults: weights *= ((1 + z) / (1 + z_ref))^(z_evol - 1) before projecting.
_Z_EVOL, _Z_REF = 2.9, 2.25


def _proj_file(args):
    """Exact weighted transfer per forest in one delta file, accumulated per z bin.

    picca's Delta.project(): delta -= weighted mean + weighted slope in log10(lambda),
    over the forest's unmasked pixels, weights = WEIGHT * ((1+z)/(1+z_ref))^(z_evol-1).
    That is the W-orthogonal projector P = I - B (B^T W B)^-1 B^T W, B = [1, u]. A
    line-of-sight mode e_j = exp(i k r_j) keeps the weighted amplitude
    T_w = e^H W P e / sum w = 1 - c^H G^-1 c / sum w, c = B^T W e, G = B^T W B.
    Each forest is also given the analytic T at its first-to-last length, as the
    forecast does.
    """
    path, ll_tab, r_tab, z_edges = args
    from astropy.io import fits
    with fits.open(path) as h:
        lam = np.asarray(h["LAMBDA"].data, float)
        wall = np.asarray(h["WEIGHT"].data, float)
    ll = np.log10(lam)
    r = np.interp(ll, ll_tab, r_tab)
    z = lam / lya._LYA_REST - 1.0
    zb = np.digitize(z, z_edges) - 1
    nz = len(z_edges) - 1
    ok_z = (zb >= 0) & (zb < nz)
    acc = {k: np.zeros((nz, len(_KPAR))) for k in ("w_exact", "w_analytic", "c_analytic")}
    acc["w"] = np.zeros(nz); acc["c"] = np.zeros(nz)
    for i in range(wall.shape[0]):
        m = wall[i] > 0
        if m.sum() < 3:
            continue
        w = wall[i, m] * ((1 + z[m]) / (1 + _Z_REF)) ** (_Z_EVOL - 1)
        u = ll[m] - np.average(ll[m], weights=w)
        B = np.stack([np.ones_like(u), u], 1)
        G = B.T @ (w[:, None] * B)
        E = np.exp(1j * np.outer(r[m], _KPAR))                 # (npix, nk)
        c = B.T @ (w[:, None] * E)                              # (2, nk)
        quad = np.einsum("ak,ab,bk->k", c.conj(), np.linalg.inv(G), c).real
        t_exact = 1.0 - quad / w.sum()
        L = r[m][-1] - r[m][0]
        t_an = lya.continuum_transfer(_KPAR, L)
        zz = zb[m]
        good = ok_z[m]
        wz = np.bincount(zz[good], weights=w[good], minlength=nz)
        cz = np.bincount(zz[good], minlength=nz).astype(float)
        acc["w_exact"] += wz[:, None] * t_exact[None, :]
        acc["w_analytic"] += wz[:, None] * t_an[None, :]
        acc["c_analytic"] += cz[:, None] * t_an[None, :]
        acc["w"] += wz; acc["c"] += cz
    return acc


def projection_check(n_files, workers):
    import glob
    fc = lya.LyaForecast(nk=20, nmu=4)
    zg = np.linspace(1.8, 4.0, 400)
    r_tab = np.array([float(fc.cosmo.comoving_radial_distance(x)) for x in zg])
    ll_tab = np.log10(lya._LYA_REST * (1 + zg))
    z_edges = fc.inp.z_edges
    zc = 0.5 * (z_edges[1:] + z_edges[:-1])
    print("exact weighted projection (picca Delta.project) vs the analytic T the forecast uses")
    print("rows: z bin; T at k_par [h/Mpc] = " + " ".join(f"{k:g}" for k in _KPAR))
    for region in ("A", "B"):
        files = sorted(glob.glob(str(_DELTAS[region] / "Delta" / "delta-*.fits.gz")))
        pick = [files[j] for j in np.linspace(0, len(files) - 1, min(n_files, len(files))).astype(int)]
        with get_context("fork").Pool(workers) as pool:
            parts = pool.map(_proj_file, [(f, ll_tab, r_tab, z_edges) for f in pick], chunksize=1)
        tot = {k: sum(p[k] for p in parts) for k in parts[0]}
        # The forecast's transfer for this region, at the same k_par.
        t_fc = fc._continuum_transfer(region, _KPAR)
        zfc = fc.z
        print(f"\nregion {region}: {len(pick)} files")
        for zt in (2.1, 2.35, 2.6, 3.0):
            j = int(np.argmin(np.abs(zc - zt)))
            if tot["w"][j] <= 0:
                continue
            ex = tot["w_exact"][j] / tot["w"][j]
            an_w = tot["w_analytic"][j] / tot["w"][j]
            jf = int(np.argmin(np.abs(zfc - zc[j])))
            print(f"  z={zc[j]:.3f} exact (weighted, gaps)  " + " ".join(f"{x:.3f}" for x in ex))
            print(f"          analytic, weight-avg     " + " ".join(f"{x:.3f}" for x in an_w))
            print(f"          forecast (coverage-avg)  " + " ".join(f"{x:.3f}" for x in t_fc[jf]))
            print(f"          mixed share 1 - T_exact  " + " ".join(f"{1 - x:.3f}" for x in ex))


# ------------------------------------------------------------------ continuum
def continuum(cuts, nk, nmu):
    print("continuum: modes with |k_par| < kpar_min dropped; ratios to kpar_min = 0")
    print(f"{'spectra':>8} {'kpar_min':>8} {'r':>5} {'s_par':>7} {'s_perp':>7} {'d_rho':>7}"
          f"  | s(r)/s(1) par/perp: none -> cut")
    for name, kw in (("combined", {}), ("auto", dict(include_cross=False)),
                     ("cross", dict(include_auto=False))):
        ref = lya.LyaForecast(nk=nk, nmu=nmu, **kw)
        r0 = {r: _summ(ref.sigmas(r)) for r in _RATIOS}
        for kc in cuts:
            fc = lya.LyaForecast(nk=nk, nmu=nmu, kpar_min=kc, **kw)
            rc = {r: _summ(fc.sigmas(r)) for r in _RATIOS}
            for r in _RATIOS:
                a, b = r0[r], rc[r]
                print(f"{name:>8} {kc:8.3f} {r:>5} {b[0] / a[0]:7.3f} {b[1] / a[1]:7.3f} {b[2] - a[2]:+7.4f}"
                      f"  | {a[0] / r0[1.0][0]:.3f}/{a[1] / r0[1.0][1]:.3f} -> "
                      f"{b[0] / rc[1.0][0]:.3f}/{b[1] / rc[1.0][1]:.3f}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("sky", "continuum", "resolution", "projection"))
    ap.add_argument("--files", type=int, default=60, help="projection: delta files sampled per region")
    ap.add_argument("--cells", type=float, nargs="+", default=[64, 16, 4, 1])
    ap.add_argument("--cuts", type=float, nargs="+", default=[0.005, 0.01, 0.016, 0.02, 0.03])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--nk", type=int, default=100)
    ap.add_argument("--nmu", type=int, default=32)
    ap.add_argument("--spectra", nargs="+", default=["combined", "auto", "cross"])
    ap.add_argument("--kpar-min", type=float, default=0.0,
                    help="sky: also drop |k_par| below this in every forecast (continuum bound)")
    a = ap.parse_args()
    if a.what == "resolution":
        hi, lo = lya.LyaForecast(), lya.LyaForecast(nk=a.nk, nmu=a.nmu)
        for r in _RATIOS:
            print(r, _summ(lo.sigmas(r)) / _summ(hi.sigmas(r)))
        return 0
    if a.what == "projection":
        projection_check(a.files, a.workers)
        return 0
    if a.what == "continuum":
        continuum(a.cuts, a.nk, a.nmu)
        return 0
    all_v = {"combined": {}, "auto": dict(include_cross=False), "cross": dict(include_auto=False)}
    variants = {k: dict(all_v[k], kpar_min=a.kpar_min) for k in a.spectra}
    rows = sky(a.cells, a.workers, a.nk, a.nmu, variants)
    report_sky(rows)
    report_absolute(rows, variants, a.nk, a.nmu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
