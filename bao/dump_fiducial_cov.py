#!/usr/bin/env python
"""Dump OUR windowed BAO covariance built at the FIDUCIAL, one file per tracer.

The BAO twin of `shapefit/dump_fiducial_cov.py`. It writes the covariance for
the configuration with the DERIVATIVES at DESI's MAP and the COVARIANCE pinned
at the fiducial -- DESI's own setup, and what §102 measured at Fisher level.
Their error bars come from a mock suite built at one cosmology and never move
with their best fit, so pinning C is what matching them means.

`mcmc.py` drives theory, synthetic mock and covariance from a single `theta`, so
a chain could only ever move all three together -- which is why that
configuration existed as a Fisher recasting and nowhere else. `--cov-dir` is the
lever that separates them, and this writes what it reads:

    python dump_fiducial_cov.py --out-dir $SCRATCH/.../bao_cov_fiducial

    python mcmc.py --space fourier --windowed --marg-linear \\
        --cosmology dr1_map --cov-dir $SCRATCH/.../bao_cov_fiducial

⚠ Expect a SMALL effect. §102 puts the BAO covariance's own cosmology dependence
at 0.4-0.6% against a ~16% derivative effect. Shapefit is the opposite ordering
(§144c: ~5% and 0.1%), which is why it got this first. This closes a gap in what
can be RUN, not a known error.

The settings below must match the run that consumes the files: `kmax`, `apmode`
and the windowed flag all reach the covariance. `mcmc.py` re-checks the window
stamp and refuses a mismatch, but nothing checks kmax, so keep the default
unless the chain is also moving off it.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tracer_forecast_emulator.bao import core as pc  # noqa: E402
from tracer_forecast_emulator.bao import windowed_cov as wc  # noqa: E402
from util import (effective_redshift, get_tracer_config, ntracers,  # noqa: E402
                  tracer_area)

TRACERS = ("BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO")
_ISO = {"BGS", "QSO"}


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tracers", nargs="+", default=list(TRACERS))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--kmax", type=float, default=pc.LABEL_KMAX_COV,
                   help="must match the consuming run (default 0.30, the BAO "
                        "Fourier fit range)")
    p.add_argument("--data-release", default="dr1")
    a = p.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    theta, hrdrag_eff = pc._to_bao_cosmo_params(
        {**pc.PARAM_DEFAULTS, **pc.resolve_cosmology("fiducial")})

    for t in a.tracers:
        apmode = "qiso" if t in _ISO else "qparqper"
        cfg = get_tracer_config(t, data_release=a.data_release)
        # Built exactly as `_sweep_fourier` builds it, so the matrix the chain
        # loads is the one it would have computed at the fiducial.
        wm = wc.bao_fit_wmatrix(t, kmax=a.kmax, apmode=apmode)
        _n = ntracers(t, a.data_release)
        info = pc.build_bao_likelihood(
            N_tracers=_n,
            theta_cosmo=theta, hrdrag=hrdrag_eff, tracer_bin=t,
            zrange=cfg["zrange"],
            # derived, as `_sweep_fourier` and the labels derive it (bao/§124)
            z_eff=effective_redshift(t, n_tracers=_n, data_release=a.data_release),
            area=tracer_area(t, a.data_release), apmode=apmode,
            wmatrix=wm, windowed_cov=True)
        C = np.asarray(info["cov_components"]["C_total"], dtype=np.float64)

        # Guard: this MUST be the windowed covariance. The shapefit twin keys on
        # C_SSC being ABSENT, which does not transfer -- bao/core.py always
        # defines the key and merely ZEROES it on the windowed branch (the
        # non-Gaussian terms are dropped there). So check the values, not the
        # keys. §135 is the case this exists for: a flag reached argparse and
        # not the builder, and the only symptom was numbers that reproduced the
        # previous run exactly.
        comps = info.get("cov_components", {})
        for name in ("C_SSC", "C_recon_shot"):
            arr = comps.get(name)
            if arr is not None and np.any(np.asarray(arr) != 0.0):
                raise RuntimeError(
                    f"{t}: {name} is non-zero, so the UNWINDOWED covariance was "
                    f"built; windowed_cov did not take")
        if not np.all(np.isfinite(C)) or C.shape[0] != C.shape[1]:
            raise RuntimeError(f"{t}: bad covariance {C.shape}")

        f = out / f"cov_{t}.npz"
        np.savez_compressed(f, cov=C, tracer=t, cosmo="fiducial",
                            windowed=True, kmax=float(a.kmax), apmode=apmode,
                            z_eff=float(info["z_eff"]))
        print(f"  {t}: {C.shape} -> {f.name}  (apmode={apmode})", flush=True)

    print(f"wrote {len(a.tracers)} covariances to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
