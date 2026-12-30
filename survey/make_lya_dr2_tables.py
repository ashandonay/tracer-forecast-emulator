#!/usr/bin/env python
"""The Lya forest's DR2 survey tables, estimated from public data.

bao/lya.py reads two survey inputs per release: the forests' pixel-noise histograms
(survey/make_lya_noise.py) and the quasar counts per redshift bin
(survey/make_lya_qso_nz.py). DR2's forests and quasar catalog are not public. What is
public is how DR2's survey differs from DR1's: the DR2 Lya BAO paper
(arXiv:2503.14739) and its figure data (doi:10.5281/zenodo.15690869) give the quasar
counts, how many quasars were observed on 1, 2, 3, ... tiles in each release, and the
sky DR2's quasars cover. This builds DR2's tables from DR1's forests and those numbers:

  noise     Each DR1 forest is counted N_DR2(t) / N_DR1(t) times, t being the number of
            tiles its quasar was observed on (Fig. 1's histograms). A forest's noise is
            set by the quasar's brightness and its exposures, and both releases draw
            from one target selection, so forests with the same t have the same noise
            distribution. The forest lengths and the continuum transfer are weighted the
            same way. The premise is only roughly true across the sky: DR1's southern
            cap predicted this way from its northern forests has BAO errors 3% too large.
  quasars   DR1's redshift distribution, scaled to DR2's count on each side of z = 2.09:
            1,289,874 at z > 1.77, of which 824,989 at z > 2.09 (Sec. II B).
  area      Both releases' quasars are put on the same healpix grid (NSIDE 64, 0.84
            deg^2). The occupied pixels overcount the footprint along its edges, by a
            length proportional to the number of pixel sides between occupied and empty
            pixels. DR1's 9,500 deg^2 fixes the overcount per side; DR2's area is its
            occupied area less the same overcount. The tiles of DESI's public plan that
            lie inside the occupied pixels cover 13,300 deg^2 for DR2, against 9,550 for
            DR1 by the same rule, so the area is good to about 2%.

DR2's own deltas and catalog replace all three: make_lya_noise.py and
make_lya_qso_nz.py run on them, given the area.

The per-quasar tile counts are COADD_NUMTILE of DR1's public redshift catalog
(zpix-main-dark.fits, 11 GB). `fetch` streams it and keeps 10 MB.

Usage (from survey/):
    python make_lya_dr2_tables.py fetch
    python make_lya_dr2_tables.py area --fig-data FIGS               # needs astropy_healpix
    python make_lya_dr2_tables.py build --fig-data FIGS --area-deg2 A --out DIR

FIGS is the unpacked desi-dr2-lya-bao-figdata.tgz. `build` writes DIR/dr2/lya/, DIR being
the DESI_REF_DATA_DIR layout. Keep the tables out of this repo, as every DR2
table is (tests/test_no_unreleased_data.py).
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import make_lya_noise as noise
import make_lya_qso_nz as qso_nz

_LYA_DR1 = Path.home() / "data" / "desi" / "lya_dr1"
_NUMTILE = _LYA_DR1 / "dr1_lya_qso_numtile.npy"
_ZCAT = "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/zcatalog/v1/zpix-main-dark.fits"
_NSIDE = 64
_Z_FOREST = 2.09
# arXiv:2503.14739 Sec. II B.
N_QSO_DR2, N_FOREST_QSO_DR2 = 1_289_874, 824_989


# ------------------------------------------------------------------ DR1 tile counts
def _get(a, b, tries=6):
    req = urllib.request.Request(_ZCAT, headers={"Range": f"bytes={a}-{b}"})
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                d = r.read()
            if len(d) == b - a + 1:
                return d
        except OSError:
            pass
        time.sleep(3 * (t + 1))
    raise RuntimeError(f"could not read bytes {a}-{b} of {_ZCAT}")


def _layout():
    """(offset of the first row, bytes per row, rows, {column: (offset, format)})."""
    b = _get(0, 89_999)
    x = b.find(b"XTENSION")
    h = b[x:].decode("latin1")
    cards = [h[k:k + 80] for k in range(0, len(h), 80)]
    end = next(k for k, c in enumerate(cards) if c.strip() == "END")
    card = {c[:8].strip(): c[10:].split("/")[0].strip().strip("'").strip()
            for c in cards[:end] if c[8:10] == "= "}
    width = dict(L=1, B=1, A=1, I=2, J=4, E=4, K=8, D=8)
    pos, cols = 0, {}
    for k in range(1, int(card["TFIELDS"]) + 1):
        n, f = re.match(r"(\d*)([A-Z])", card[f"TFORM{k}"]).groups()
        cols[card[f"TTYPE{k}"]] = (pos, f)
        pos += int(n or 1) * width[f]
    if pos != int(card["NAXIS1"]):
        raise ValueError("the redshift catalog's row layout was misread")
    return x - (-(end + 1) * 80 // 2880) * 2880, pos, int(card["NAXIS2"]), cols


def _stream(args):
    first, stop, start, width, cols, wanted = args
    fmt = {"K": ">i8", "I": ">i2", "J": ">i4", "L": "u1"}
    keep = ("TARGETID", "COADD_NUMTILE", "ZCAT_PRIMARY")
    dt = np.dtype(dict(names=keep, formats=[fmt[cols[c][1]] for c in keep],
                       offsets=[cols[c][0] for c in keep], itemsize=width))
    out = []
    for a in range(first, stop, 60_000):
        b = min(a + 60_000, stop)
        d = np.frombuffer(_get(start + a * width, start + b * width - 1), dt)
        d = d[np.isin(d["TARGETID"], wanted) & (d["ZCAT_PRIMARY"] == ord("T"))]
        out.append(np.column_stack([d["TARGETID"].astype("i8"), d["COADD_NUMTILE"].astype("i8")]))
    return np.concatenate(out)


def fetch(workers: int):
    from astropy.io import fits
    wanted = np.asarray(fits.getdata(qso_nz._SRC, "QSOCAT")["TARGETID"], np.int64)
    start, width, n, cols = _layout()
    e = np.linspace(0, n, 4 * workers + 1).astype(int)
    with ProcessPoolExecutor(workers) as ex:
        t = np.concatenate(list(ex.map(_stream, [(a, b, start, width, cols, wanted)
                                                 for a, b in zip(e[:-1], e[1:])])))
    t = t[np.argsort(t[:, 0])]
    if t.shape[0] != wanted.size or not np.array_equal(t[:, 0], np.sort(wanted)):
        raise ValueError(f"{t.shape[0]} tile counts for {wanted.size} quasars")
    np.save(_NUMTILE, t)
    print(f"wrote {_NUMTILE}: {t.shape[0]} quasars")


# ------------------------------------------------------------------------- the tables
class TileWeight:
    """DR2 over DR1 quasars at each forest's tile count."""

    def __init__(self, numtile, ratio):
        self.tid, self.t, self.ratio = numtile[:, 0], numtile[:, 1], ratio

    def __call__(self, targetid):
        j = np.minimum(np.searchsorted(self.tid, targetid), self.tid.size - 1)
        if not np.array_equal(self.tid[j], targetid):
            raise ValueError("a forest's quasar has no tile count")
        return self.ratio[self.t[j]]


def tile_ratio(fig_data: Path):
    y1, y3 = (np.loadtxt(fig_data / f"Y{k}_numtile.csv", delimiter=",", skiprows=1) for k in (1, 3))
    if not np.array_equal(y1[:, 0], y3[:, 0]) or not np.array_equal(y1[:, 0], np.arange(len(y1))):
        raise ValueError("the two tile-count histograms have different bins")
    return y3[:, 1] / np.where(y1[:, 1] > 0, y1[:, 1], 1)


def occupied(pixels):
    """(occupied area, area of one pixel times the sides facing an empty pixel) in deg^2."""
    from astropy_healpix import HEALPix
    hp = HEALPix(nside=_NSIDE, order="nested")
    m = np.zeros(hp.npix, bool)
    m[pixels] = True
    n = hp.neighbours(np.nonzero(m)[0])[::2]             # SW, NW, NE, SE: the four sides
    a = hp.pixel_area.to_value("deg2")
    return m.sum() * a, int(((n >= 0) & ~m[n]).sum()) * a


def area(fig_data: Path):
    from astropy import units as u
    from astropy.io import fits
    from astropy_healpix import HEALPix
    q = fits.getdata(qso_nz._SRC, "QSOCAT")
    q = q[q["Z"] > qso_nz._Z_TRACER_MIN]
    dr1 = np.unique(HEALPix(nside=_NSIDE, order="nested").lonlat_to_healpix(
        q["TARGET_RA"] * u.deg, q["TARGET_DEC"] * u.deg))
    occ1, edge1 = occupied(dr1)
    occ2, edge2 = occupied(np.asarray(fits.getdata(fig_data / "radec.fits")["HPXPIXEL"], int))
    per_side = (occ1 - noise._AREA_DESI_DR1_DEG2) / edge1
    out = float(round(occ2 - per_side * edge2))
    print(f"occupied area {occ1:.0f} (DR1), {occ2:.0f} (DR2) deg^2; overcount {per_side:.3f} of a "
          f"pixel per side; DR2 footprint {out:.0f} deg^2")
    return out


def qso_counts():
    from astropy.io import fits
    z = np.asarray(fits.getdata(qso_nz._SRC, "QSOCAT")["Z"], float)
    z = z[z > qso_nz._Z_TRACER_MIN]
    hi = z > _Z_FOREST
    w = np.where(hi, N_FOREST_QSO_DR2 / hi.sum(), (N_QSO_DR2 - N_FOREST_QSO_DR2) / (~hi).sum())
    e = qso_nz._EDGES
    return np.column_stack([e[:-1], e[1:], np.histogram(z, e, weights=w)[0]])


def build(fig_data: Path, area_deg2: float, out: Path, workers: int):
    numtile = np.load(_NUMTILE)
    ratio = tile_ratio(fig_data)
    out = out / "dr2" / "lya"
    out.mkdir(parents=True, exist_ok=True)
    how = ("ESTIMATE from public data (survey/make_lya_dr2_tables.py): DR1's forests, each counted "
           "N_DR2(t)/N_DR1(t) times at its quasar's tile count t (arXiv:2503.14739 Fig. 1)")
    for region in ("A", "B"):
        d = noise.build(noise._SRC[region], workers, region=region,
                        forest_weight=TileWeight(numtile, ratio), area_deg2=area_deg2)
        n = d["zq_counts"].sum()
        d.update(n_forests_dr1=d["n_forests"], n_forests=np.float64(n),
                 tile_count_ratio=ratio, source=np.str_(how))
        # Tallies of DR1's own pixels, which the weights do not apply to.
        for k in ("n_valid_pixels", "n_nonpositive_noise_pixels", "meansnr_percentiles",
                  "area_check_cells_deg2", "area_check_occupied_deg2"):
            d.pop(k)
        np.savez_compressed(out / noise._OUT_NAME[region], **d)
        print(f"region {region}: {int(d['n_forests_dr1'])} DR1 forests -> {n:.0f}")
    t = qso_counts()
    np.savetxt(out / "dr2_lya_qso_tracer_counts.csv", t, delimiter=",", fmt=("%.2f", "%.2f", "%.1f"),
               comments="# ", header=(
                   f"ESTIMATE from public data (survey/make_lya_dr2_tables.py): DR1's redshift distribution, scaled "
                   f"to DR2's {N_QSO_DR2} tracers at z > {qso_nz._Z_TRACER_MIN} and {N_FOREST_QSO_DR2} at "
                   f"z > {_Z_FOREST} (arXiv:2503.14739)\nz_lo,z_hi,n"))
    print(f"wrote {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help=f"stream DR1's per-quasar tile counts into {_NUMTILE}")
    f.add_argument("--workers", type=int, default=8)
    g = sub.add_parser("area", help="print DR2's footprint area")
    b = sub.add_parser("build", help="write {out}/dr2/lya/")
    for x in (g, b):
        x.add_argument("--fig-data", type=Path, required=True,
                       help="the unpacked desi-dr2-lya-bao-figdata.tgz (doi:10.5281/zenodo.15690869)")
    b.add_argument("--area-deg2", type=float, required=True, help="what `area` prints")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.workers)
    elif a.cmd == "area":
        area(a.fig_data)
    else:
        build(a.fig_data, a.area_deg2, a.out, a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
