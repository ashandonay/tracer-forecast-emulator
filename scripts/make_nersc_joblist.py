"""Emit the (tracer, N) job list for the NERSC window-kernel array.

Run LOCALLY. Every repo-derived quantity -- parent catalogue, redshift cut, FKP
pivot -- is resolved here, where `fkp_analytic_cov.fkp_p0_for` and the vendored
n(z) tables are known good, and written into the job list as literals. The
NERSC side (`bao/thecov_kernels.py`) then imports nothing from this repo, which
is what keeps it clear of desilike and torch and of the version skew recorded
in `reference_bedcosmo_env`.

The pivot in particular must not be re-derived remotely: §49/§53 record it as a
per-tracer measured quantity back-solved from the vendored tables, and §77
killed the last uniform 1e4. A hardcoded Eq-8.4 value on the NERSC side would
silently reintroduce that bug.

Usage (from repo root, emulator env):
    python scripts/make_nersc_joblist.py                      # 6x6 grid minus LRG2
    python scripts/make_nersc_joblist.py --n-factors 1.0      # one N per tracer
    python scripts/make_nersc_joblist.py --skip ""            # include LRG2 too
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bao"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "shapefit"))

def _n_factors(tracer, n_points):
    """N_tracers sample points spanning THIS tracer's own design box.

    The boxes are per-tracer and differ substantially -- BGS 0.45-1.60,
    QSO 0.28-1.25, ELG2 0.45-1.35 against 0.35-1.50 for the LRG bins. A single
    hardcoded list samples outside some boxes while missing the edges of
    others, which is node-hours spent measuring nothing. `ntracers_range`
    returns absolute counts; the factors are those over the DR1 passed count.

    1.0 is forced in even when it is not on the grid: every ratio in the
    analysis is against fiducial, so the reference point has to exist.
    """
    import numpy as np
    from util import ntracers, ntracers_range
    n1 = ntracers(tracer, "dr1")
    lo, hi = (x / n1 for x in ntracers_range(tracer, "dr1"))
    # Space each side of 1.0 separately rather than appending 1.0 to a linspace
    # over the whole box. Appending produced near-duplicates wherever the grid
    # happened to land close to fiducial -- BGS got 1.0 and 1.025, QSO 1.0 and
    # 1.0075 -- which is two ~2h node-hours measuring the same point. The boxes
    # are asymmetric about 1.0, so the points are split in proportion to each
    # side's width.
    span_lo, span_hi = 1.0 - lo, hi - 1.0
    n_lo = max(2, int(round((n_points - 1) * span_lo / (span_lo + span_hi))) + 1)
    n_hi = max(2, n_points - n_lo + 1)
    pts = np.concatenate([np.linspace(lo, 1.0, n_lo),
                          np.linspace(1.0, hi, n_hi)])
    return sorted({round(float(x), 4) for x in pts})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-factors", nargs="+", type=float, default=None,
                   help="override: same factors for every tracer. Default is "
                        "per-tracer, spanning each one's own design box.")
    p.add_argument("--n-points", type=int, default=6,
                   help="sample points per tracer when --n-factors is not given")
    # Defaulted to ["LRG2"] while LRG2's kernels existed locally. §110 invalidated
    # every kernel built on the fit's own kmin, LRG2's included, so that default
    # silently produced a FIVE-tracer joblist when six were needed -- and the
    # array indices shift with it, so the omission shows up as a missing tracer
    # rather than an error. Skip explicitly if you mean to.
    p.add_argument("--skip", nargs="*", default=[],
                   help="tracers to omit (e.g. --skip LRG2 if you already have "
                        "its kernels ON THE CURRENT GRID -- check the kmin in "
                        "the filename before assuming you do)")
    p.add_argument("--analysis", choices=("shapefit", "bao"), default="shapefit",
                   help="which analysis's tracer bins to emit; they differ at "
                        "0.8<z<1.1 (bao: LRG3_ELG1, shapefit: LRG3)")
    p.add_argument("--omega-m", nargs="+", type=float, default=None,
                   help="Build kernels at these Omega_m as well as (or instead "
                        "of) the fiducial (S145). One job per (tracer, N, Om). "
                        "Omit for the fiducial only, which is what every "
                        "existing joblist means. The point of a non-fiducial "
                        "run is to MEASURE how wrong frozen fiducial kernels "
                        "are off-fiducial -- the frozen-kernel rescale is "
                        "validated on the N axis (S122) and unvalidated on "
                        "this one.")
    p.add_argument("--out", default="scripts/nersc_joblist.tsv")
    args = p.parse_args()

    import fkp_analytic_cov as fac

    # shapefit and BAO do NOT share the 0.8<z<1.1 bin: BAO fits the combined
    # LRG3_ELG1, shapefit fits LRG3 alone (DESI 2024 V Sec 2). Emitting
    # shapefit's map for a BAO run would build a kernel for a bin BAO never
    # uses and skip the one it does.
    if args.analysis == "bao":
        from windowed_cov import _BAO_SAMPLE as _SAMPLE
    else:
        from compare_to_desi import _DESI_SAMPLE as _SAMPLE

    rows = []
    for tracer, sample in _SAMPLE.items():
        if tracer in (args.skip or []):
            continue
        # e.g. "LRG_GCcomb_z0.6-0.8" -> parent "LRG", z (0.6, 0.8).
        m = re.match(r"(.+)_GCcomb_z([\d.]+)-([\d.]+)$", sample)
        if not m:
            raise ValueError(f"cannot parse sample name {sample!r}")
        parent, zmin, zmax = m.group(1), float(m.group(2)), float(m.group(3))
        p0 = fac.fkp_p0_for(tracer)
        nfs = args.n_factors or _n_factors(tracer, args.n_points)
        for nf in nfs:
            for om in (args.omega_m or [None]):
                rows.append((tracer, parent, zmin, zmax, p0, nf, om))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        # The omega_m column is emitted ONLY when asked for, so existing
        # six-column joblists and the SLURM script that reads them are unchanged.
        if args.omega_m:
            f.write("# label\tparent\tzmin\tzmax\tfkp_p0\tn_factor\tomega_m\n")
            for r in rows:
                f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]:.6g}\t"
                        f"{r[5]}\t{r[6]:.4f}\n")
        else:
            f.write("# label\tparent\tzmin\tzmax\tfkp_p0\tn_factor\n")
            for r in rows:
                f.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]:.6g}\t{r[5]}\n")

    print(f"wrote {out}  ({len(rows)} jobs)")
    print(f"  SLURM array range: 0-{len(rows) - 1}")
    seen, nfs = {}, {}
    for r in rows:
        seen.setdefault(r[0], (r[1], r[2], r[3], r[4]))
        nfs.setdefault(r[0], []).append(r[5])
    print(f"\n{'tracer':>6s} {'parent':>18s} {'zmin':>6s} {'zmax':>6s} "
          f"{'P0_fkp':>8s}  N factors (this tracer's design box)")
    for t, (par, z0, z1, p0) in seen.items():
        print(f"{t:>6s} {par:>18s} {z0:>6.2f} {z1:>6.2f} {p0:>8.0f}  "
              + ", ".join(f"{x:g}" for x in nfs[t]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
