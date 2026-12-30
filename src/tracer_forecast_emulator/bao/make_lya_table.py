#!/usr/bin/env python
"""Write the Lya_QSO table bedcosmo loads into its emulator slot.

    python make_lya_table.py --out $SCRATCH/tracer-forecast-emulator/bao/models/dr1/base/lya/v1_absolute/Lya_QSO.npz

By default (--output absolute) the table is the forecast's own sigma(D_H/r_d),
sigma(D_M/r_d) and their correlation at z_eff = 2.33, as the other tracers'
emulators give them. --output ratio_to_nominal writes sigma(N)/sigma(N_nominal)
and rho(N) - rho(N_nominal) instead, for rescaling a reference block. Both come
from bao/lya.py's forecast at DESI's fiducial cosmology, on n_ratio =
N/N_nominal in [1e-3, 1e2]. --data-release picks the survey and N_nominal. The keys are documented in lya.write_table. Takes
~10 min (one Fisher per grid point).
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
    ap.add_argument("--output", choices=("absolute", "ratio_to_nominal"), default="absolute")
    ap.add_argument("--data-release", choices=("dr1", "dr2"), default="dr1")
    a = ap.parse_args()
    repo = Path(__file__).resolve().parent.parent
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True).stdout.strip())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out = lya.write_table(a.out, lya.LyaForecast(data_release=a.data_release), output=a.output,
                          provenance=f"tracer-forecast-emulator {commit}{'-dirty' if dirty else ''}, "
                                     "bao/make_lya_table.py")
    v, r = out["values"], out["log_n_ratio"]
    names = list(out["target_names"])
    for x in (0.01, 0.1, 0.5, 1.0, 2.0, 10.0):
        i = int(np.abs(r - np.log(x)).argmin())
        print(f"n_ratio {x:6.2f}: " + " ".join(f"{n} {v[i, j]:+.5g}" for j, n in enumerate(names)))
    print(f"nominal sigma(alpha_par/perp) {out['nominal_sigma_alpha_par']:.5f}/{out['nominal_sigma_alpha_perp']:.5f} "
          f"rho {out['nominal_rho']:+.4f}; provenance {out['provenance']}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
