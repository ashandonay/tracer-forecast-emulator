#!/usr/bin/env python
"""How complete is every cached thecov kernel, and what is left to resume?

Completeness cannot be read from the filesystem. A kernel is a pickle whose
`WinKernel` array is allocated at full size and filled ROW BY ROW, with NaN as
the "not computed yet" sentinel, so a 0%-complete file and a 100%-complete one
are the SAME SIZE. Measured directly (bao/S108): a 45/58 partial ELG2 kernel was
520 MB, LARGER than a COMPLETE 269 MB one at another Omega_m, and re-pulling it
moved it 45 -> 18 rows uncomputed at byte-identical size. Nor are sizes
comparable across Omega_m: the mode-sampling axis grows as the box does, so the
shape is (58, 89, 15, 6) at Om 0.20 and (58, 71, 15, 6) at 0.50.

So the only way to know is to load it and count non-finite rows, which is what
this does. It also separates the two failure modes the loader distinguishes:

  PARTIAL    rows never started (their [0,0,0] is NaN) -- a killed job; resume.
  TRUNCATED  every row started but NaNs remain -- a broken TRANSFER; re-fetch.
             S108 records SFTP truncating a kernel twice with neither file size
             nor an apparently-successful session catching it.

Per-row cost spans ~64x and is set by the randoms count and the box volume
(which grows as Omega_m FALLS), so `--rate` turns rows-remaining into hours
using whichever measured rates are known.

Usage (from bao/, emulator env):
    python audit_kernels.py                 # the bao tree
    python audit_kernels.py --analysis shapefit
    python audit_kernels.py --incomplete    # only what needs work
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import pickle
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from util import thecov_kernels_dir  # noqa: E402

# Measured seconds per row, from the build logs. Keyed (tracer, omega_m); the
# nearest known Omega_m for that tracer is used as a fallback, and cost rises
# steeply as Omega_m falls because the comoving box grows.
RATES = {
    ("LRG1", 0.95): 33, ("LRG1", 0.80): 33, ("LRG1", 0.65): 34,
    ("LRG2", 0.50): 112,
    ("LRG3", 0.80): 235, ("LRG3_ELG1", 0.80): 235,
    ("ELG2", 0.50): 838,
    ("QSO", 0.20): 2100,
    ("BGS", 0.80): 126, ("BGS", 0.95): 126,
}

_NAME = re.compile(
    r"kernels_(?P<t>.+?)_n(?P<n>[0-9.]+)_kmin(?P<kmin>[0-9.]+)"
    r"(?:_kmax(?P<kmax>[0-9.]+))?(?:_om(?P<om>[0-9.]+))?"
    r"(?:_w0(?P<w0>-?[0-9.]+)_wa(?P<wa>-?[0-9.]+))?\.npz$")
# Files that carry no grid in the name at all -- `kernels_<T>_nersc.npz` and
# friends. They predate the convention S110/util.thecov_kernel_path settled and
# nothing resolves to them, so they are listed as UNTRACKED rather than silently
# reported as "?" with a blank Omega_m, which reads like a real kernel.
_LEGACY = re.compile(r"kernels_(?P<t>[A-Za-z0-9_]+)_nersc\.npz$")


def _rate(tracer, om):
    cands = [(abs((k[1] or 0) - (om or 0.3152)), v)
             for k, v in RATES.items() if k[0] == tracer]
    return min(cands)[1] if cands else None


def audit(path: Path):
    m = _NAME.match(path.name)
    if m:
        meta = m.groupdict()
    else:
        lm = _LEGACY.match(path.name)
        meta = {"t": (lm.group("t") if lm else path.name[:22]),
                "n": "?", "kmin": "?", "kmax": None, "om": None,
                "untracked": True}
    try:
        with open(path, "rb") as f:
            g = pickle.load(f)
        W = np.asarray(g.WinKernel)
    except Exception as exc:
        return {**meta, "state": "UNREADABLE", "note": str(exc)[:60]}
    nrow = W.shape[0]
    todo = int((~np.isfinite(W[:, 0, 0, 0])).sum())
    nbad = int((~np.isfinite(W)).sum())
    if meta.get("untracked"):
        state = "UNTRACKED"          # no grid in the name; nothing resolves here
    elif todo:
        state = "PARTIAL"
    elif nbad:
        state = "TRUNCATED"          # every row started, NaNs remain
    else:
        state = "complete"
    return {**meta, "state": state, "rows": nrow, "todo": todo,
            "shape": "x".join(str(s) for s in W.shape),
            "mb": path.stat().st_size / 1048576}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", default="bao", choices=["bao", "shapefit"])
    ap.add_argument("--incomplete", action="store_true",
                    help="list only files that need building or re-fetching")
    a = ap.parse_args()

    d = thecov_kernels_dir(a.analysis)
    files = sorted(d.glob("kernels_*.npz"))
    if not files:
        print(f"no kernels under {d}")
        return 1
    print(f"{d}\n{len(files)} files\n")
    print(f"{'tracer':<11}{'n':>6}{'Om':>8}{'kmax':>6}  {'state':<10}"
          f"{'rows':>9}{'MB':>7}  {'shape':<16}{'est. remaining':>15}")
    rows, tot_h = [], 0.0
    for p in files:
        r = audit(p)
        if a.incomplete and r["state"] in ("complete", "UNTRACKED"):
            continue
        om = float(r["om"]) if r.get("om") else None
        est = ""
        if r["state"] == "PARTIAL":
            s = _rate(r.get("t"), om)
            if s:
                h = r["todo"] * s / 3600.0
                tot_h += h
                est = f"{r['todo']} rows ~{h:.1f} h"
            else:
                est = f"{r['todo']} rows"
        elif r["state"] == "TRUNCATED":
            est = "re-fetch"
        omtxt = f"{om:.4f}" if om else "fid"
        if r.get("w0"):
            omtxt += "w"          # flat w0waCDM; w0/wa are in the filename
        done = r.get("rows", 0) - r.get("todo", 0)
        prog = f"{done}/{r.get('rows', '?')}"
        print(f"{r.get('t','?'):<11}{r.get('n','?'):>6}{omtxt:>8}"
              f"{r.get('kmax') or '-':>6}  {r['state']:<10}{prog:>9}"
              f"{r.get('mb',0):>7.0f}  {r.get('shape',''):<16}{est:>15}")
        rows.append(r)
    n_ok = sum(1 for r in rows if r["state"] == "complete")
    print(f"\n  complete {n_ok} / {len(rows)} listed"
          f"{'   (Om...w: a flat w0waCDM build)' if any(r.get('w0') for r in rows) else ''}")
    if tot_h:
        print(f"  estimated compute left: {tot_h:.1f} h "
              f"(rates are measured per (tracer, Omega_m); cost rises steeply "
              f"as Omega_m falls)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
