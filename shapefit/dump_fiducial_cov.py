"""Dump OUR windowed covariance built at the FIDUCIAL, one file per tracer.

For the DESI-configuration sweep (S148): DESI's sigmas come from an EZmock
covariance built at the FIDUCIAL with only the theory at their best fit
(`mcmc.py:cosmology`, from S71). Our pipeline's single `--cosmology` knob moves
both, so the matching run is `--cosmology dr1_map --cov-file <this>`: the flag
places the derivatives, the file pins the covariance.

    python dump_fiducial_cov.py --out-dir $SCRATCH/.../cov_fiducial

Then:

    COSMO=dr1_map WINDOW=ours MARG_LINEAR=1 COV_DIR=<that dir> ./run_mcmc_sweep.sh
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tracer_forecast_emulator.shapefit import mcmc
from tracer_forecast_emulator.shapefit import window_matrix as wmx
from tracer_forecast_emulator.shapefit import compare_to_desi as ctd

TRACERS = ("BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracers", nargs="+", default=list(TRACERS))
    p.add_argument("--theory", default="rept")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for t in a.tracers:
        base = ctd.our_forecast(t, theory=a.theory, windowed=True)
        wm = wmx.load_wmatrix(t, np.asarray(base["info"]["observable"].k[0]))
        info = mcmc.build(t, a.theory, cosmo="fiducial", wmatrix=wm,
                          windowed_cov=True)
        C = np.asarray(info["cov_components"]["C_total"], dtype=np.float64)
        # Guard: this MUST be the windowed thecov covariance, not desilike's
        # unwindowed Gaussian+SSC. S135 is the case where a flag reached argparse
        # and not the builder, and the only symptom was numbers that reproduced
        # the previous run exactly.
        comps = set(info.get("cov_components", {}))
        if "C_SSC" in comps:
            raise RuntimeError(
                f"{t}: C_SSC present, so the UNWINDOWED covariance was built; "
                f"windowed_cov did not take (components: {sorted(comps)})")
        f = out / f"cov_{t}.npz"
        np.savez_compressed(f, cov=C, tracer=t, cosmo="fiducial",
                            windowed=True, theory=a.theory)
        print(f"  {t}: {C.shape} -> {f}  (components: {', '.join(sorted(comps))})",
              flush=True)
    print(f"wrote {len(a.tracers)} covariances to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
