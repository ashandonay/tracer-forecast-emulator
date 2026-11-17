#!/usr/bin/env python
"""Write the Lya_QSO ratio table bedcosmo loads into its emulator slot.

    python make_lya_table.py --out $SCRATCH/bedcosmo/num_tracers/emulator/bao/models/dr1/base/lya/v1_ratio_to_nominal/Lya_QSO.npz

The table is sigma(N)/sigma(N_nominal) for sigma(D_H/r_d) and sigma(D_M/r_d), and
rho(N) - rho(N_nominal), from bao/lya.py's DR1 forecast at DESI's fiducial
cosmology, on n_ratio = N/N_nominal in [1e-3, 1e2]. Its keys are documented in
lya.write_ratio_table. Takes ~10 min (one Fisher per grid point).
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from tracer_forecast_emulator.bao import lya


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = Path(__file__).resolve().parent.parent
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = lya.write_ratio_table(a.out, provenance=f"tracer-forecast-emulator {commit}{'-dirty' if dirty else ''}, "
                                                  "bao/make_lya_table.py")
    v, r = out["values"], out["log_n_ratio"]
    for x in (0.01, 0.1, 0.5, 1.0, 2.0, 10.0):
        i = int(np.abs(r - np.log(x)).argmin())
        print(f"n_ratio {x:6.2f}: ratio_DH {v[i,0]:.4f} ratio_DM {v[i,1]:.4f} delta_rho {v[i,2]:+.4f}")
    print(f"nominal sigma(alpha_par/perp) {out['nominal_sigma_alpha_par']:.5f}/{out['nominal_sigma_alpha_perp']:.5f} "
          f"rho {out['nominal_rho']:+.4f}; provenance {out['provenance']}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
