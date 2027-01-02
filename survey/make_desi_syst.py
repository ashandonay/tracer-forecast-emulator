#!/usr/bin/env python
"""DESI DR1's systematic covariance per tracer, for `tracer_forecast_emulator.desi_syst`.

    python make_desi_syst.py --analysis bao                  # print the table, seconds
    python make_desi_syst.py --analysis shapefit             # ~1 min per tracer
    python make_desi_syst.py --analysis shapefit --tracers QSO

Prints paste-ready entries and, per tracer, the largest difference from the stored table
in units of the statistical errors.

BAO: covariance(bao-recon_syst) - covariance(bao-recon_stat-only), both in the dilation
parameters (q_par, q_per), or q_iso where DESI fits one. ELG2's difference has a slightly
negative eigenvalue, which is set to zero.

ShapeFit: DESI adds its systematics to the power spectrum covariance (DESI 2024 V
Sec. 5.8), so each tracer needs two Fisher forecasts with the same theory and window: one
with the covariance DESI fits with (HOD, rotation and photometric terms included), one
with its statistical part. The difference of the two parameter covariances is the
systematic covariance. The statistical part is DESI's mock covariance times one number:
the smallest generalized eigenvalue of the HOD file against it, the largest multiple that
leaves a positive systematic part. It equals DESI's mock-to-data factor (DESI 2024 V
Table 3) times 1.146 in every bin.

Reads the DR1 likelihood files under ~/data/desi/bao_dr1/likelihoods.
"""
import argparse
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from tracer_forecast_emulator.desi_syst import DESI_SYST_COV

_UNIT = 1e-6


def _clip(cov):
    w, v = np.linalg.eigh(0.5 * (cov + cov.T))
    return (v * np.clip(w, 0.0, None)) @ v.T


def bao(tracer):
    """(systematic, statistical) covariance of (q_par, q_per), or of q_iso."""
    import h5py
    from tracer_forecast_emulator.bao import desi_reference as ref

    def read(name):
        with h5py.File(ref._LIK_DIR / name, "r") as f:
            return np.atleast_2d(np.asarray(f["covariance/value"][...], dtype=float))

    stat = read(ref._BAO_RECON_FILE[tracer])
    return _clip(read(ref._BAO_RECON_SYST_FILE[tracer]) - stat), stat


def shapefit(tracer):
    """(systematic, statistical) covariance of (ln qiso, ln qap, ln f_sigmar, m), at qiso = qap = 1."""
    from tracer_forecast_emulator.shapefit import compare_to_desi as cmp

    edges = np.column_stack([np.arange(0.02, 0.1999, 0.005), np.arange(0.025, 0.2001, 0.005)])
    mocks = cmp.read_desi_cov(cmp._cov_path(tracer, rotated=True, thetacut=True), edges)
    hod = cmp.read_desi_bundle(cmp.fs_bundle(tracer, "hod"), edges)["cov"]
    full = cmp.read_desi_bundle(cmp.fs_bundle(tracer, "full"), edges)["cov"]
    scale = float(np.linalg.eigvals(np.linalg.solve(mocks, hod)).real.min())
    window = cmp.rotated_window(cmp.fs_bundle(tracer, "full"))

    def parameter_cov(cov):
        out = cmp.our_forecast(tracer, cov_override=cov, theory="rept", wmatrix=window)
        t, names = out["targets"], ("qiso", "qap", "f_sigmar", "m")
        sigma = np.array([t[f"sigma_{n}"] for n in names])
        sigma[2] /= float(out["info"]["f_sigmar_ref"])
        rho = np.eye(4)
        for i in range(4):
            for j in range(i + 1, 4):
                rho[i, j] = rho[j, i] = t[f"rho_{names[i]}_{names[j]}"]
        return rho * np.outer(sigma, sigma)

    stat = parameter_cov(scale * mocks)
    return _clip(parameter_cov(full) - stat), stat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", choices=sorted(DESI_SYST_COV), required=True)
    ap.add_argument("--tracers", nargs="+", help="default: every bin of the analysis")
    args = ap.parse_args()
    for tracer in args.tracers or DESI_SYST_COV[args.analysis]:
        syst, stat = {"bao": bao, "shapefit": shapefit}[args.analysis](tracer)
        stored = np.array(DESI_SYST_COV[args.analysis].get(tracer, np.zeros_like(syst))) * _UNIT
        scale = np.sqrt(np.diag(stat))
        drift = np.abs((syst - stored) / np.outer(scale, scale)).max()
        rows = ", ".join("[" + ", ".join(f"{v / _UNIT:.3f}" for v in row) + "]" for row in syst)
        print(f'        "{tracer}": [{rows}],   # largest change {drift:.1e}', flush=True)


if __name__ == "__main__":
    main()
