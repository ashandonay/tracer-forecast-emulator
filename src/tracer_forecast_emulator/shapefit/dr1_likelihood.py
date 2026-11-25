"""DESI DR1's compressed ShapeFit likelihood, with the mean labels' theory.

The data are DESI 2024 V's ShapeFit-alone fits (Appendix A, Eqs. A.1-A.12;
`desi_reference.datavector`): per tracer, (D_V/r_d, D_H/D_M, f sigma_s8, m) at
DESI's z_eff, with a 4x4 covariance. The six tracers are independent, so the
24x24 covariance is block diagonal.

The theory is the mean labels' own computation, `fourier_space`'s
`ShapeFitPowerSpectrumExtractor` (`_get_mean_extractor`) with the f_sigmar
coefficient conversion the mean worker applies, read at each tracer's DESI
z_eff:

    D_V/r_d = qiso * (D_V/r_d)_fid,   D_H/D_M = qap * (D_H/D_M)_fid,
    f sigma_s8 = fix_desilike_fsigmar(f_sigmar, dm),   m = dm.

The first two are the extractor's own D_V/r_d and D_H/D_M of theta, so they
are the mean labels' qiso and qap times the extractor's fiducial.

One cosmoprimo `Cosmology` serves all six tracers. The extractor's desilike
pipeline builds it as `fiducial.clone(**params)` with no redshift-specific
setting, so handing the first extractor's instance to the other five gives
what each would compute on its own, for one CLASS run instead of six
(`tests/shapefit/test_dr1_likelihood.py` checks this).

This module serves bedcosmo's tempered DR1 ShapeFit prior
(`bedcosmo.num_tracers.prior`): `evaluate` computes the theory on a file of
cosmologies, which bedcosmo fits a surrogate to and reweights its chains with.

    python -m tracer_forecast_emulator.shapefit.dr1_likelihood evaluate \\
        --in thetas.npz --out theory.npz --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from tracer_forecast_emulator.shapefit import core as sf_core
from tracer_forecast_emulator.shapefit import desi_reference

# DESI's order of the ShapeFit-alone fits (Appendix A).
TRACERS: Tuple[str, ...] = ("BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO")
QUANTITIES: Tuple[str, ...] = desi_reference.DESI_ORDER


def data() -> Dict[str, np.ndarray]:
    """{'z': (6,), 'mean': (24,), 'cov': (24, 24), 'tracers', 'quantities'}."""
    z, means, cov = [], [], np.zeros((4 * len(TRACERS),) * 2)
    for i, t in enumerate(TRACERS):
        zi, vec, C = desi_reference.datavector(t)
        z.append(zi)
        means.append(vec)
        cov[4 * i:4 * i + 4, 4 * i:4 * i + 4] = C
    return {"z": np.array(z), "mean": np.concatenate(means), "cov": cov,
            "tracers": np.array(TRACERS), "quantities": np.array(QUANTITIES)}


def _extractor_vector(extractor) -> List[float]:
    return [float(extractor.DV_over_rd), float(extractor.DH_over_DM),
            desi_reference.fix_desilike_fsigmar(extractor.f_sigmar, extractor.dm),
            float(extractor.dm)]


def theory(sample: Dict[str, float], shared_cosmo: bool = True) -> np.ndarray:
    """(24,) theory vector at an omega-basis `sample`, in `data()`'s order.

    `shared_cosmo=False` runs every extractor through its own pipeline, as the
    mean worker does; it is the reference the shared path is tested against.
    Raises ValueError outside the Omega_m domain (`core._check_omega_m`).
    """
    from tracer_forecast_emulator.shapefit import fourier_space as fs

    params = sf_core._to_mean_extractor_params({**sf_core.PARAM_DEFAULTS, **sample})
    zs = data()["z"]
    out = []
    cosmo = None
    for t, z in zip(TRACERS, zs):
        extractor = fs._get_mean_extractor(t, float(z))
        if cosmo is None or not shared_cosmo:
            extractor(**params)
            extractor.get()
            cosmo = extractor.cosmo.cosmo
        else:
            calculator = extractor.cosmo
            try:
                extractor.cosmo = cosmo
                extractor.calculate()
                extractor.get()
            finally:
                extractor.cosmo = calculator
        out.extend(_extractor_vector(extractor))
    return np.array(out)


def log_likelihood(sample: Dict[str, float]) -> float:
    d = data()
    r = theory(sample) - d["mean"]
    return float(-0.5 * r @ np.linalg.solve(d["cov"], r))


def _worker(args):
    i, sample = args
    try:
        return i, theory(sample), None
    except Exception:
        return i, None, traceback.format_exc()


def _worker_init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def evaluate(thetas: np.ndarray, param_names: List[str], workers: int = 1,
             maxtasksperchild: int = 50) -> Tuple[np.ndarray, List[str | None]]:
    """theory() on each row of thetas (N, D); rows that fail are NaN."""
    rows = [dict(zip(param_names, map(float, x))) for x in thetas]
    out = np.full((len(rows), 4 * len(TRACERS)), np.nan)
    errors: List[str | None] = [None] * len(rows)
    t0 = time.perf_counter()
    if workers > 1:
        import multiprocessing as mp
        _worker_init()
        # The extractors leak inside desilike/cosmoprimo as the covar workers
        # do (bao/core.generate_dataset), so workers are recycled.
        with mp.get_context("spawn").Pool(workers, initializer=_worker_init,
                                          maxtasksperchild=maxtasksperchild) as pool:
            for n, (i, vec, err) in enumerate(
                    pool.imap_unordered(_worker, list(enumerate(rows))), 1):
                if vec is not None:
                    out[i] = vec
                errors[i] = err
                if n % 20 == 0 or n == len(rows):
                    print(f"  {n}/{len(rows)}  {time.perf_counter() - t0:.0f} s",
                          flush=True)
    else:
        for i, row in enumerate(rows):
            _, vec, err = _worker((i, row))
            if vec is not None:
                out[i] = vec
            errors[i] = err
    return out, errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate", help="theory() on every row of an .npz of cosmologies")
    ev.add_argument("--in", dest="inp", required=True,
                    help=".npz with `thetas` (N, D) and `param_names` (D,)")
    ev.add_argument("--out", required=True)
    ev.add_argument("--workers", type=int, default=1)
    ev.add_argument("--maxtasksperchild", type=int, default=50)
    sub.add_parser("data", help="print the data vector")
    args = ap.parse_args(argv)

    if args.cmd == "data":
        d = data()
        for i, t in enumerate(TRACERS):
            print(t, d["z"][i], d["mean"][4 * i:4 * i + 4])
        return
    with np.load(args.inp, allow_pickle=False) as f:
        thetas = np.asarray(f["thetas"], dtype=np.float64)
        names = [str(n) for n in f["param_names"]]
    theory_vecs, errors = evaluate(thetas, names, args.workers, args.maxtasksperchild)
    failed = [e for e in errors if e is not None]
    d = data()
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"param_names": names, "tracers": list(TRACERS),
            "quantities": list(QUANTITIES), "n_failed": len(failed),
            "extractor": {k: str(v) for k, v in
                          __import__("tracer_forecast_emulator.shapefit.fourier_space",
                                     fromlist=["x"]).mean_build_args().items()},
            "argv": sys.argv}
    np.savez(out, thetas=thetas, param_names=np.array(names), theory=theory_vecs,
             z=d["z"], data_mean=d["mean"], data_cov=d["cov"],
             metadata=json.dumps(meta))
    print(f"{len(thetas) - len(failed)}/{len(thetas)} evaluated -> {out}")
    if failed:
        print("first failure:\n" + failed[0])


if __name__ == "__main__":
    main()
