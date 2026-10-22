"""The density axis ALONE, in the label metric, at the fiducial cosmology.

S122 validated the block rescale on the covariance DIAGONAL (1.4-13.7%).
S154 validated it OFF-fiducial (2.71% in sigma, at Om 0.50). Nobody has scored
it in the label metric at the fiducial cosmology, which is the cell production
actually sits in along the N axis.

  rescaled : fiducial n=1.0 kernels, blocks 9-13 x r and 14 x r^2   <- production
  built    : kernels built AT this density (frame_fixed=False)      <- ground truth

Both at the DESI fiducial cosmology, so geometry is identical and only the
density treatment differs.
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from tracer_forecast_emulator.shapefit import core as sf_core
from tracer_forecast_emulator.shapefit import fourier_space as fs
from tracer_forecast_emulator.shapefit import window_matrix as wmx
from tracer_forecast_emulator.shapefit import frozen_kernel_check as fkc
from tracer_forecast_emulator.shapefit.compare_to_desi import FID_SAMPLE
from util import get_tracer_config, tracer_area, ntracers

# LRG2 is the only tracer with off-density kernels on the CORRECTED kmin=0.01
# grid (n0.35 and n1.5, which bracket its full tracers.yaml design box). The
# rest of the multi-N sweep predates S110 and `validate_kernel_grid` refuses it.
# The BAO tree has none at all, so that grid's density axis is validated only by
# borrowing this number.
T = "LRG2"
N_FACTORS = (0.35, 1.5)
cfg = get_tracer_config(T, data_release="dr1")
N_dr1 = float(ntracers(T, "dr1"))


def arm(n_factor, extra):
    sample = {**FID_SAMPLE, "N_tracers": N_dr1 * n_factor}
    with fkc._spy(extra) as cap:
        targets = fs.run_fisher(
            sample, tracer_bin=T, zrange=tuple(cfg["zrange"]),
            z_eff=float(cfg["z_eff"]), area=tracer_area(T, "dr1"),
            windowed_cov=True, wmatrix=wmx.fit_wmatrix(T))
    sig = np.array([targets[f"sigma_{n}"] for n in fkc._PHYS])
    rho = np.array([targets[f"rho_{fkc._PHYS[i]}_{fkc._PHYS[j]}"]
                    for i, j in fkc._PAIRS])
    return np.asarray(cap["C"]), sig, rho, fkc.target_cov(targets)


print(f"{'n_factor':>9} {'D_J data':>10} {'D_J tgt':>10} {'max|sig-1|':>11} "
      f"{'max|drho|':>10}   sigma ratios (rescaled/built)")
for nf in N_FACTORS:
    Cr, sr, rr, Tr = arm(nf, dict())                      # production rescale
    Cb, sb, rb, Tb = arm(nf, dict(frame_fixed=False))     # built at this density
    d = np.linalg.norm(Cr - Cb) / np.linalg.norm(Cb)
    assert d > 0, "arms identical -- frame_fixed did not reach thecov"
    err = max(abs(a / b - 1.0) for a, b in zip(sr, sb))
    print(f"{nf:>9.2f} {fkc.jeffreys(Cr, Cb):>10.4f} {fkc.jeffreys(Tr, Tb):>10.5f} "
          f"{err:>10.2%} {np.max(np.abs(rr - rb)):>10.4f}   "
          + "  ".join(f"{a/b:.4f}" for a, b in zip(sr, sb)))
