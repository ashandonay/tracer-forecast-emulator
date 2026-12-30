#!/usr/bin/env python
"""Reduce one release's LSS catalogues to the survey tables the forecast reads.

Self-contained on purpose: numpy and fitsio only, no imports from this repo, so it
runs where the catalogues live and only a few hundred kB come back. For each tracer
bin it writes, under {out}/{release}/,

    nz_slices/{bin}_nz_slices.csv     as survey/make_nz_slices.py
    nz_slices/{bin}_desi_nx.csv       as survey/make_desi_nx.py
    fkp_moments/{bin}_fkp_moments.npz as survey/make_fkp_moments.py (BAO bins)

which is the layout DESI_REF_DATA_DIR expects, plus summary.json (footprint areas,
galaxy counts, FKP pivots) and the kernel job lists for nersc_thecov_kernels.sh.

    source /global/common/software/desi/desi_environment.sh main
    python nersc_make_tables.py --release dr2 --cat-dir <LSScats dir> \\
        --bgs BGS_BRIGHT-21.35 --out $SCRATCH/tfe_tables

What each quantity means, and why it is weighted as it is, is documented in the
three builders above. What differs here:

  * The slice edges, midpoints and fiducial volumes come from the vendored DR1
    `{bin}_nz_slices.csv` (--slices-dir). Edges and midpoints are the same for every
    release; a volume scales with the footprint area alone.
  * The area is measured: DESI's randoms have 2,500 points per deg^2 per file before
    any redshift cut, so it is (NGC + SGC rows of file 0) / 2500, rounded to 1 deg^2.
  * The combined bin's FKP pivot is back-solved from this release's own weights, as
    `fkp_analytic_cov.fkp_p0_for` does.

`--check DIR` compares the result with existing tables (run on the DR1 catalogues
against data/dr1, it reproduces them) and writes nothing.

Tables made from a release that is not public must not be committed: this repo is
public. Keep them outside it and point DESI_REF_DATA_DIR at --out.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

RANDOMS_PER_DEG2 = 2500.0
NRAN = 2                 # random files per cap, as every vendored table uses
NBINS, SLICE_BINS = 2000, 200
# Per-parent linear bias in the combined catalogue's WEIGHT; see make_fkp_moments.py.
B_PARENT = {"LRG": 2.0, "ELG": 1.2}
CAPS = ("NGC", "SGC")

# bin -> (catalogue, zmin, zmax, catalogue whose footprint is the bin's area, analyses)
BINS = {
    "BGS": ("{bgs}", 0.1, 0.4, "{bgs}", ("bao", "shapefit")),
    "LRG1": ("LRG", 0.4, 0.6, "LRG", ("bao", "shapefit")),
    "LRG2": ("LRG", 0.6, 0.8, "LRG", ("bao", "shapefit")),
    "LRG3": ("LRG", 0.8, 1.1, "LRG", ("shapefit",)),
    "LRG3_ELG1": ("LRG+ELG_LOPnotqso", 0.8, 1.1, "LRG", ("bao",)),
    "ELG2": ("ELG_LOPnotqso", 1.1, 1.6, "ELG_LOPnotqso", ("bao", "shapefit")),
    "QSO": ("QSO", 0.8, 2.1, "QSO", ("bao", "shapefit")),
}


def _parent_is_elg(path, d, stem):
    """Which rows of a combined-catalogue file are ELGs, by matching the parent files.

    The combined file stacks its two parents' rows. A target can be in both, so a row
    belongs to the parent holding its TARGETID at its redshift and, where both do, to
    the one whose NX it carries. The tags must account for every parent row in range."""
    import fitsio
    dist, counts = [], []
    lo, hi = d["Z"].min(), d["Z"].max()
    for parent in stem.split("+"):                       # LRG, ELG_LOPnotqso
        q = fitsio.read(str(path).replace(stem, parent), columns=["TARGETID", "Z", "NX"])
        q = q[(q["Z"] >= lo) & (q["Z"] <= hi)]
        q = q[np.argsort(q["TARGETID"])]
        if np.any(q["TARGETID"][1:] == q["TARGETID"][:-1]):
            raise SystemExit(f"{path.name}: repeated TARGETID in parent {parent}")
        j = np.minimum(np.searchsorted(q["TARGETID"], d["TARGETID"]), q.size - 1)
        same = (q["TARGETID"][j] == d["TARGETID"]) & (np.abs(q["Z"][j] - d["Z"]) < 1e-6)
        dist.append(np.where(same, np.abs(d["NX"] / q["NX"][j] - 1), np.inf))
        counts.append(q.size)
    is_elg = dist[1] < dist[0]
    lost = int((~np.isfinite(np.minimum(*dist))).sum())
    got = [int((~is_elg).sum()), int(is_elg.sum())]
    if lost or got != counts:
        raise SystemExit(f"{path.name}: parents not recovered: {lost} rows unmatched, "
                         f"tagged LRG, ELG = {got} against {counts} in the parent files")
    return is_elg


def _read(paths, cols, zmin, zmax, combined=None, match_parents=False):
    """In-bin rows of `cols`, as float64. The cut is closed at zmin, as the slices are.

    For a combined catalogue (`combined` is its stem) an `ELG` mask is added. It comes
    from WEIGHT_RF, finite for ELGs only, where the file has it, and from matching the
    parent files where it does not (or with `match_parents`)."""
    import fitsio
    out = {c: [] for c in cols + (["ELG"] if combined else [])}
    for p in paths:
        extra = []
        if combined:
            has_rf = "WEIGHT_RF" in fitsio.FITS(str(p))[1].get_colnames() and not match_parents
            extra = ["WEIGHT_RF"] if has_rf else ["TARGETID", "NX"]
        d = fitsio.read(str(p), columns=list(dict.fromkeys(cols + extra)))
        d = d[(d["Z"] >= zmin) & (d["Z"] < zmax)]
        for c in cols:
            out[c].append(d[c].astype("f8"))
        if combined:
            out["ELG"].append(np.isfinite(d["WEIGHT_RF"]) if has_rf
                              else _parent_is_elg(p, d, combined))
    return {c: np.concatenate(v) for c, v in out.items()}


def _area(cat_dir, stem):
    import fitsio
    n = sum(fitsio.FITS(str(cat_dir / f"{stem}_{c}_0_clustering.ran.fits"))[1].get_nrows()
            for c in CAPS)
    return float(round(n / RANDOMS_PER_DEG2))


def _read_csv(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def _hist(x, w, nbins):
    """(weighted-mean x, summed w) of the occupied cells of an even grid over x."""
    e = np.linspace(x.min(), x.max(), nbins + 1)
    j = np.clip(np.digitize(x, e) - 1, 0, nbins - 1)
    ws = np.bincount(j, weights=w, minlength=nbins)
    xs = np.bincount(j, weights=x * w, minlength=nbins)
    keep = ws > 0
    return xs[keep] / ws[keep], ws[keep]


def build(name, cat_dir, slices_dir, bgs, match_parents=False):
    stem, zmin, zmax, area_stem, _ = BINS[name]
    stem, area_stem = stem.format(bgs=bgs), area_stem.format(bgs=bgs)
    combined = "+" in stem
    parents = dict(combined=stem if combined else None, match_parents=match_parents)
    ref = _read_csv(slices_dir / f"{name}_nz_slices.csv")
    zlo, zhi, zmid, vol = (ref[k].astype("f8") for k in ("zlow", "zhigh", "zmid", "Vol_bin_file"))
    area = _area(cat_dir, area_stem)

    dat = _read([cat_dir / f"{stem}_{c}_clustering.dat.fits" for c in CAPS],
                ["Z", "WEIGHT"], zmin, zmax, **parents)
    ran = _read([cat_dir / f"{stem}_{c}_{i}_clustering.ran.fits"
                 for c in CAPS for i in range(NRAN)],
                ["Z", "WEIGHT", "NX", "WEIGHT_FKP"], zmin, zmax, **parents)

    edges = np.append(zlo, zhi[-1])
    n = len(zlo)
    wsum = np.histogram(dat["Z"], edges, weights=dat["WEIGHT"])[0]
    if not np.all(wsum > 0):
        raise SystemExit(f"{name}: empty redshift slices {np.flatnonzero(wsum <= 0).tolist()}")
    vol = vol * area / ref["file_area_deg2"].astype("f8")
    slices = {"zmid": zmid, "zlow": zlo, "zhigh": zhi, "slice_fraction": wsum / wsum.sum(),
              "nbar_file": wsum / vol, "Nbin_file": wsum, "Vol_bin_file": vol,
              "source_file": [f"{stem}_{{NGC,SGC}}_clustering.dat.fits"] * n,
              "file_area_deg2": [area] * n}

    z, w, nx, wf = (ran[c] for c in ("Z", "WEIGHT", "NX", "WEIGHT_FKP"))
    i = np.digitize(z, edges) - 1
    ok = (i >= 0) & (i < n)

    def s(x, sel=ok):
        return np.bincount(i[sel], weights=x[sel], minlength=n)

    elg = ran["ELG"] if combined else np.zeros(z.size, dtype=bool)
    ntot = np.zeros(n)
    for tag in (elg, ~elg):
        num, den = s(nx * w * wf, ok & tag), s(w * wf, ok & tag)
        ntot += np.divide(num, den, out=np.zeros(n), where=den > 0)
    s1 = s(w)
    desi_nx = {"zmid": zmid, "zlow": zlo, "zhigh": zhi,
               "nbar_desi_nx": s(nx * w * wf) / s(w * wf), "S1_weight": s1,
               "w_fkp_mean": s(wf * w) / s1, "p0_eff": s((1 / wf - 1) / nx * w) / s1,
               "nbar_total": ntot}
    p0 = float(np.mean((1 / desi_nx["w_fkp_mean"] - 1) / ntot))
    if not combined:
        # A single-parent weight inverts to its own NX at one constant pivot.
        spread = np.ptp(desi_nx["p0_eff"]) / p0
        if spread > 1e-6:
            raise SystemExit(f"{name}: FKP pivot varies by {spread:.1e} across slices")

    # The combined catalogue's WEIGHT carries each parent's bias and its NX is the
    # parent's own density: divide the first out, take the density from the FKP weight.
    def debias(x):
        return x["WEIGHT"] / (np.where(x["ELG"], B_PARENT["ELG"], B_PARENT["LRG"])
                              if combined else 1.0)

    inside = z > zmin                     # make_fkp_moments cuts zmin < z < zmax
    dens = (1 / wf - 1) / p0 if combined else nx
    wd = debias(ran)
    alpha = float(debias(dat)[dat["Z"] > zmin].sum()) / float(wd[inside].sum())
    nx_b, w_b = _hist(dens[inside], wd[inside], NBINS)
    order = np.argsort(i[inside], kind="stable")
    si, sd, sw = i[inside][order], dens[inside][order], wd[inside][order]
    cut = np.searchsorted(si, np.arange(n + 1))
    parts = [_hist(sd[a:b], sw[a:b], SLICE_BINS) for a, b in zip(cut[:-1], cut[1:])]
    med = mx = 0.0
    if combined:
        got = s(dens * w * wf) / s(w * wf)
        med, mx = (float(f(np.abs(got / ntot - 1))) for f in (np.median, np.max))
    moments = dict(nx=nx_b, wsum=w_b, alpha=alpha, p0=p0, tracer=name, zmin=zmin, zmax=zmax,
                   n_randoms=int(inside.sum()), combined_med_dev=med, combined_max_dev=mx,
                   slice_nx=np.concatenate([p[0] for p in parts]),
                   slice_wsum=np.concatenate([p[1] for p in parts]),
                   slice_offsets=np.cumsum([0] + [p[0].size for p in parts]).astype(np.int64))
    info = {"catalogue": stem, "zrange": [zmin, zmax], "area_deg2": area,
            "galaxies": int((dat["Z"] > zmin).sum()), "fkp_p0": p0, "alpha": alpha}
    if combined:
        info["density_vs_nbar_total_max_dev"] = mx
        info["galaxies_LRG_ELG"] = [int((~dat["ELG"]).sum()), int(dat["ELG"].sum())]
    return slices, desi_nx, moments, info


def bias_weight_check(cat_dir):
    """Median combined / parent ratio of WEIGHT and of NX for the same galaxies.

    The tables assume the combined catalogue's WEIGHT carries `B_PARENT`'s biases and
    its NX is the parent's own density (ratio 1); this shows whether a release's does."""
    import fitsio
    out = {}
    for parent in ("LRG", "ELG_LOPnotqso"):
        a, b = (fitsio.read(str(cat_dir / f"{st}_SGC_clustering.dat.fits"),
                            columns=["TARGETID", "Z", "WEIGHT", "NX"])
                for st in ("LRG+ELG_LOPnotqso", parent))
        a, b = (x[(x["Z"] > 0.8) & (x["Z"] < 1.1)] for x in (a, b))
        _, ia, ib = np.intersect1d(a["TARGETID"], b["TARGETID"], return_indices=True)
        out[parent] = {c: float(np.median(a[c][ia] / b[c][ib])) for c in ("WEIGHT", "NX")}
    return out


def _compare(name, new, ref_dir):
    """Largest relative difference per table against existing ones."""
    worst = {}
    for kind, tab in zip(("nz_slices", "desi_nx"), new[:2]):
        old = _read_csv(ref_dir / "nz_slices" / f"{name}_{kind}.csv")
        worst[kind] = max(float(np.max(np.abs(np.asarray(v, dtype="f8") / old[k].astype("f8") - 1)))
                          for k, v in tab.items() if k in old and k != "source_file")
    p = ref_dir / "fkp_moments" / f"{name}_fkp_moments.npz"
    if p.exists():
        old = np.load(p)
        worst["fkp_moments"] = max(
            float(np.max(np.abs(np.asarray(new[2][k], dtype="f8") - old[k])
                         / np.maximum(np.abs(old[k]), 1e-300)))
            if np.shape(new[2][k]) == old[k].shape else float("inf")
            for k in ("nx", "wsum", "alpha", "p0", "slice_nx", "slice_wsum"))
        worst["slice_offsets_equal"] = bool(np.array_equal(new[2]["slice_offsets"], old["slice_offsets"]))
    return worst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--release", required=True, help="output folder name, e.g. dr2")
    ap.add_argument("--cat-dir", type=Path, required=True,
                    help="directory of *_clustering.{dat,ran}.fits")
    ap.add_argument("--bgs", required=True, help="the release's BGS sample, e.g. BGS_BRIGHT-21.5")
    ap.add_argument("--slices-dir", type=Path,
                    default=Path(__file__).resolve().parents[1]
                    / "src/tracer_forecast_emulator/data/dr1/nz_slices",
                    help="the vendored DR1 nz_slices folder")
    ap.add_argument("--out", type=Path, help="root to write {release}/ under")
    ap.add_argument("--bins", nargs="+", default=list(BINS), choices=list(BINS))
    ap.add_argument("--match-parents", action="store_true",
                    help="tag the combined bin by matching its parents even if WEIGHT_RF exists")
    ap.add_argument("--check", type=Path, metavar="DIR",
                    help="compare with the tables in DIR (e.g. data/dr1); write nothing")
    a = ap.parse_args()
    if (a.out is None) == (a.check is None):
        ap.error("give exactly one of --out and --check")

    root = a.out / a.release if a.out else None
    summary, failed = {}, []
    for name in a.bins:
        try:
            new = build(name, a.cat_dir, a.slices_dir, a.bgs, a.match_parents)
        except (SystemExit, ValueError, OSError) as exc:
            print(f"{name} FAILED: {exc}", flush=True)
            failed.append(name)
            continue
        summary[name] = new[3]
        print(name, json.dumps(new[3]), flush=True)
        if a.check:
            print("   max relative difference:", _compare(name, new, a.check), flush=True)
            continue
        for sub in ("nz_slices", "fkp_moments"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        for kind, tab in zip(("nz_slices", "desi_nx"), new[:2]):
            with open(root / "nz_slices" / f"{name}_{kind}.csv", "w", newline="") as f:
                wr = csv.writer(f, lineterminator="\n")
                wr.writerow(tab)
                wr.writerows(zip(*(v if isinstance(v, list) else v.tolist() for v in tab.values())))
        if "bao" in BINS[name][4]:
            np.savez(root / "fkp_moments" / f"{name}_fkp_moments.npz", **new[2])
    if "LRG3_ELG1" in a.bins:
        summary["combined_over_parent"] = ratio = bias_weight_check(a.cat_dir)
        print("combined / parent:", json.dumps(ratio))
        for parent, b in (("LRG", B_PARENT["LRG"]), ("ELG_LOPnotqso", B_PARENT["ELG"])):
            if abs(ratio[parent]["WEIGHT"] / b - 1) > 0.02 or abs(ratio[parent]["NX"] - 1) > 0.02:
                print(f"WARNING: expected WEIGHT ratio {b} and NX ratio 1 for {parent}; "
                      "LRG3_ELG1's tables are wrong for this release.")
    if a.out:
        (root / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        for analysis in ("bao", "shapefit"):
            rows = [(b, summary[b]) for b in a.bins
                    if b in summary and analysis in BINS[b][4]]
            (root / f"joblist_{analysis}.tsv").write_text(
                "# label\tparent\tzmin\tzmax\tfkp_p0\tn_factor\n" + "".join(
                    f"{b}\t{s['catalogue']}\t{s['zrange'][0]}\t{s['zrange'][1]}\t"
                    f"{s['fkp_p0']:.2f}\t1.0\n" for b, s in rows))
        print("wrote", root)
    if failed:
        print("FAILED bins:", " ".join(failed))
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
