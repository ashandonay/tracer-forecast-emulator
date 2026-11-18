"""Regression harness for the ShapeFit error/mean generators.

Dumps the 10 emulator targets (4 sigmas + 6 rhos) -- plus the raw covariance
blocks, observable k-grid, marginalized 4x4 physical covariance, template
fiducials and the mean-pipeline (qiso, qap, f_sigmar, m) -- over a fixed grid,
and exact-compares two dumps. Run it before and after any change that could
perturb the numbers without changing this repo: a desilike, cosmoprimo, scipy
or numpy upgrade (same rationale as bao/regress_sigmas.py: these outputs are
emulator training labels; a silent numeric shift mislabels every dataset
generated afterwards).

The covar arm runs the PRODUCTION cell (windowed covariance + convolved
derivatives, S162), so it needs this tracer's thecov kernels and window matrix
on disk. Dumps written before S162 are the unwindowed cell, and ones written
before S164 record no `build_args`; `compare` refuses either kind as a
baseline rather than reporting a thousand differing arrays.

Run from the ``shapefit/`` directory.
"""

from __future__ import annotations

# First, before anything loads numpy: importing regress pins BLAS to one thread.
from tracer_forecast_emulator.regress import cli, record, write_dump

import argparse
import warnings
from typing import Dict, Tuple

import numpy as np


warnings.filterwarnings("ignore")

from tracer_forecast_emulator.shapefit import fourier_space
from tracer_forecast_emulator.shapefit.fourier_space import sf_core
from tracer_forecast_emulator.util import ntracers, record_build_args, tracer_area


# ---------------------------------------------------------------------------
# Fixed evaluation grid
# ---------------------------------------------------------------------------
# Deliberately hard-coded rather than sampled: the point is byte-
# reproducibility across two interpreters, so nothing here may depend on RNG,
# dict ordering, or an env-dependent default. Every point stays inside
# DEFAULT_PRIORS (omega basis) and respects high_z_matter_dom (w0 + wa <= 0).

TRACERS: Tuple[str, ...] = ("BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO")

# (label, omega_cdm, omega_b, h, ln10A_s, n_s, w0, wa, N_factor)
#   N = N_factor * dr1 passed count
COSMO_GRID: Tuple[Tuple[str, float, float, float, float, float, float, float, float], ...] = (
    ("fid",     0.1200, 0.02237, 0.6736, 3.036394, 0.9649, -1.00,  0.00, 1.00),
    ("lowOc",   0.0500, 0.02237, 0.6736, 3.036394, 0.9649, -1.00,  0.00, 1.00),
    ("highOc",  0.3000, 0.02237, 0.6736, 3.036394, 0.9649, -1.00,  0.00, 1.00),
    ("lowH",    0.1200, 0.02180, 0.4500, 3.036394, 0.9649, -1.00,  0.00, 1.00),
    ("highH",   0.1200, 0.02290, 0.9000, 3.036394, 0.9649, -1.00,  0.00, 1.00),
    ("lowA",    0.1200, 0.02237, 0.6736, 2.300, 0.9000, -1.00,  0.00, 1.00),
    ("highA",   0.1250, 0.02237, 0.6736, 3.700, 1.0300, -1.00,  0.00, 0.55),
    ("w0wa",    0.1200, 0.02237, 0.6736, 3.036394, 0.9649, -0.80, -0.60, 1.45),
)

# The footprint is per TRACER, not per release (S54), so this cannot be a
# module constant at all. It was `dataset_area("dr1")` = 7500 for every tracer,
# which is 1.31x the true LRG area and 1.27x the ELG area -- and because
# build_shapefit_likelihood only falls back to tracer_area when `area is None`,
# passing it explicitly OVERRODE the corrected geometry. The golden was
# therefore pinning a footprint production does not use, and would have gone on
# passing while the real path changed underneath it.
#
# Same failure as the bao golden pinning z_eff (commit 19dc4b3): a harness that
# freezes an input stops testing the code that derives it.
def _area(tracer: str) -> float:
    return tracer_area(tracer, "dr1")


def _sample_for(row) -> Dict[str, float]:
    """Grid row -> full sample dict (without N_tracers)."""
    _, oc, ob, h, lnA, ns, w0, wa, _ = row
    return {"omega_cdm": oc, "omega_b": ob, "h": h,
            "ln10A_s": lnA, "n_s": ns, "w0": w0, "wa": wa}


# ---------------------------------------------------------------------------
# Dump
# ---------------------------------------------------------------------------
def _dump_covar(out: Dict[str, np.ndarray], tracer: str) -> None:
    """Error-pipeline path: build the likelihood, capture the raw desilike
    surfaces (C_gauss / C_SSC / C_total, observable k-grid and data vector)
    and the marginalized physical 4x4 + the 10 emulator targets on top."""
    _cells = []
    N_fid = float(ntracers(tracer, "dr1"))
    for row in COSMO_GRID:
        label, N_factor = row[0], row[8]
        sample = _sample_for(row)
        theta = sf_core._to_shapefit_cosmo_params(sample)
        # The LABELS' cell: thecov's windowed covariance AND the matching
        # window on the derivatives. Until S162 this called
        # `build_shapefit_likelihood` directly and inherited windowed_cov=False,
        # so the harness pinned the unwindowed Gaussian + SSC -- a cell
        # production left behind at S151. It therefore could not have caught a
        # change in the windowed covariance, which is most of what the labels
        # are. `build_prod_likelihood` is the same build `run_fisher` uses.
        info = fourier_space.build_prod_likelihood(
            {**sample, "N_tracers": N_factor * N_fid},
            tracer_bin=tracer,
            area=_area(tracer),
        )
        _cells.append(info["build_args"])
        pfx = f"covar/{tracer}/{label}"

        # Raw desilike surfaces.
        for name, arr in info["cov_components"].items():
            record(out, f"{pfx}/cov/{name}", arr)
        observable = info["observable"]
        record(out, f"{pfx}/obs_k",
                np.concatenate([np.asarray(k) for k in observable.k]))
        record(out, f"{pfx}/obs_ells", np.asarray(observable.ells))
        record(out, f"{pfx}/obs_flatdata", observable.flatdata)

        # Template fiducials + derived z_eff.
        record(out, f"{pfx}/z_eff", info["z_eff"])
        record(out, f"{pfx}/f_sigmar_fid", info["f_sigmar_fid"])
        record(out, f"{pfx}/m_fid", info["m_fid"])

        # Marginalized physical 4x4 and the emulator targets.
        cov_phys = fourier_space._sf_fisher_reduction(info)
        record(out, f"{pfx}/cov_phys", cov_phys)
        targets = fourier_space.fisher_cov_to_emulator_targets(cov_phys)
        for name, val in zip(fourier_space.TARGET_NAMES, targets):
            record(out, f"{pfx}/{name}", val)

    record_build_args(out, tracer, "covar", _cells)


def _dump_mean(out: Dict[str, np.ndarray], tracer: str) -> None:
    """Mean-pipeline path: per-tracer extractor at the fiducial-cosmology
    z_eff derived per sample, the same convention generate_mean_data.py uses."""
    fid_sample = _sample_for(COSMO_GRID[0])
    theta_fid = sf_core._to_shapefit_cosmo_params(fid_sample)
    from desilike.theories.primordial_cosmology import get_cosmo

    cosmo_fid = get_cosmo(("DESI", dict(theta_fid)))
    fo_fid = cosmo_fid.get_fourier()
    from tracer_forecast_emulator.util import get_tracer_config, ntracers

    # DR1-only harness (COSMO_GRID is a DR1 box), so the release is pinned.
    cfg = get_tracer_config(tracer, data_release="dr1")
    # Record the fiducial-cosmology, DR1-count z_eff as a diagnostic anchor
    # only. Production no longer uses a single frozen z_eff (S42), so this is
    # NOT the z the rows below are evaluated at -- passing z_eff=None makes the
    # worker derive it per sample from that sample's N_tracers (not its
    # cosmology, S159), which is what generate_mean_data.py does. Pinning it
    # here would leave the harness blind to the very dependence S42 added.
    try:
        z_eff = sf_core._fs_compute_z_eff(
            tracer_bin=tracer, cosmo=cosmo_fid, fo=fo_fid,
            area_deg2=_area(tracer), b1=float(cfg.get("bias_recon", 2.0)),
            n_tracers=ntracers(tracer, "dr1"), data_release="dr1",
        )
    except (FileNotFoundError, ValueError):
        z_eff = float(cfg["z_eff"])
    record(out, f"mean/{tracer}/z_eff", z_eff)

    N_fid = float(ntracers(tracer, "dr1"))
    for row in COSMO_GRID:
        label, N_factor = row[0], row[8]
        # N_tracers is a mean-emulator INPUT since S42 and it moves z_eff, so
        # the grid's lowN/highN rows must reach the mean dump too -- otherwise
        # the golden pins a dependence it never exercises.
        sample = {**_sample_for(row), "N_tracers": N_factor * N_fid}
        _s, vals, tb = fourier_space._worker_run_mean_targets(
            (sample, tracer, None, None, _area(tracer), "dr1")
        )
        if vals is None:
            raise RuntimeError(f"mean extractor failed for {tracer}/{label}:\n{tb}")
        for name, val in zip(sf_core.MEAN_TARGET_NAMES, vals):
            record(out, f"mean/{tracer}/{label}/{name}", val)
    # The extractor's resolved configuration (S164); one per tracer, the same
    # on every row by construction.
    record_build_args(out, tracer, "mean", [fourier_space.mean_build_args()])


def cmd_dump(args: argparse.Namespace) -> int:
    out: Dict[str, np.ndarray] = {}
    tracers = args.tracers or list(TRACERS)
    for tracer in tracers:
        print(f"[dump] {tracer} mean ...", flush=True)
        _dump_mean(out, tracer)
        if not args.mean_only:
            print(f"[dump] {tracer} covar ...", flush=True)
            _dump_covar(out, tracer)
    write_dump(out,
               "covar: windowed thecov covariance + convolved derivatives "
               "(the production cell, S162); mean: ShapeFitPowerSpectrumExtractor",
               args.out)
    return 0


def _add_dump_args(d: argparse.ArgumentParser) -> None:
    d.add_argument("--mean-only", action="store_true",
                   help="skip the covar path (much faster smoke run)")


def main() -> int:
    return cli("shapefit", __doc__, TRACERS, cmd_dump, add_dump_args=_add_dump_args)


if __name__ == "__main__":
    raise SystemExit(main())
