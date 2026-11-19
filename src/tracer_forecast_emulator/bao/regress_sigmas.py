"""Regression harness for the BAO error generator.

Dumps the sigma-triplets -- plus the raw covariance blocks, observable k-grid
and marginalized Fisher underneath them -- over a fixed grid, and exact-compares
two dumps. Run it before and after any change that could perturb the numbers
without changing this repo: a desilike, cosmoprimo, scipy or numpy upgrade.

Worth the ceremony because these outputs become emulator training *labels*. A
silent numerical shift does not announce itself; it mislabels every dataset
generated afterwards, and the cost surfaces much later as a mis-trained model.

A dump takes ~15 min for all 6 tracers (two Fourier arms, theta and fiducial
coordinates); `--config-only` skips the slower Fourier
path. Run from the ``bao/`` directory -- DESI bundle paths resolve relative to
it.
"""

from __future__ import annotations

# First, before anything loads numpy: importing regress pins BLAS to one thread.
from tracer_forecast_emulator.regress import cli, record, write_dump

import argparse
import warnings
from typing import Dict, Tuple

import numpy as np


warnings.filterwarnings("ignore")

from tracer_forecast_emulator.bao import core
from tracer_forecast_emulator.bao import config_space
from tracer_forecast_emulator.bao import fourier_space
from tracer_forecast_emulator.util import ntracers, record_build_args, resolved_call


# ---------------------------------------------------------------------------
# Fixed evaluation grid
# ---------------------------------------------------------------------------
# Deliberately hard-coded rather than sampled: the point is byte-reproducibility
# across two interpreters, so nothing here may depend on RNG, dict ordering, or
# an env-dependent default.
#
# Every point stays inside the PHYSICAL region of DEFAULT_PRIORS. The Om prior
# runs down to 0.01, but omega_cdm goes negative below Om ~= 0.0507 -- roughly
# 4% of the prior box is unphysical, and a CLASS failure there would be
# pre-existing noise rather than a migration signal. Constraints respected:
# valid_densities (0 <= Om + Ok <= 1) and high_z_matter_dom (w0 + wa <= 0).

TRACERS: Tuple[str, ...] = ("BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO")

# (label, Om, Ok, w0, wa, hrdrag, N_factor)  -- N = N_factor * dr1 passed count
COSMO_GRID: Tuple[Tuple[str, float, float, float, float, float, float], ...] = (
    ("fid",       0.3152,  0.00,  -1.00,   0.00,   99.08, 1.00),
    ("lowOm",     0.1500,  0.00,  -1.00,   0.00,   99.08, 1.00),
    ("highOm",    0.6000,  0.00,  -1.00,   0.00,   99.08, 1.00),
    ("openK",     0.3000,  0.20,  -1.00,   0.00,   99.08, 1.00),
    ("closedK",   0.3500, -0.15,  -1.00,   0.00,   99.08, 1.00),
    ("w0wa",      0.3152,  0.00,  -0.80,  -0.60,   99.08, 1.00),
    ("lowN",      0.2800,  0.05,  -1.20,   0.20,   85.00, 0.55),
    ("highN",     0.4000, -0.05,  -0.90,  -0.30,  130.00, 1.45),
)

# The Fourier dump used a single `config_space._AREA` (7500) for every tracer
# while the config dump used the per-tracer footprint, which is exactly the
# asymmetry `fourier_space._resolve_area` documents. Passing None here resolves
# per tracer, so the two dumps describe the same survey and `compare-frames`
# means something.
_AREA = None


def _sample_for(row) -> Tuple[Dict[str, float], float]:
    """Grid row -> (cosmology overrides, absolute N_tracers) for a tracer."""
    _, Om, Ok, w0, wa, hrdrag, _ = row
    return {"Om": Om, "Ok": Ok, "w0": w0, "wa": wa, "hrdrag": hrdrag}, None


# ---------------------------------------------------------------------------
# Dump
# ---------------------------------------------------------------------------
def _dump_config(out: Dict[str, np.ndarray], tracer: str) -> None:
    """Config-space sigma-triplets -- the production training-data driver.

    Touches desilike only via BAOPowerSpectrumTemplate / DampedBAOWiggles* /
    get_cosmo, none of which changed numerically, so this is the path that
    should migrate for free.
    """
    init = {"tracer": tracer}
    gen = config_space.XiSigmaGenerator(**init)
    N_fid = float(ntracers(tracer, "dr1"))
    # The config arm's build_args (shapefit/§164): the generator's construction
    # and its sigma_triplet call, bound against their real signatures with the
    # defaults applied, minus the per-sample N and cosmology.
    G = config_space.XiSigmaGenerator
    _cells = []
    for row in COSMO_GRID:
        label, N_factor = row[0], row[6]
        cosmo, _ = _sample_for(row)
        call = {"N_tracers": N_factor * N_fid, **cosmo}
        res = gen.sigma_triplet(**call)
        _cells.append({
            **{f"init.{k}": v for k, v in resolved_call(G.__init__, init).items()},
            **{f"call.{k}": v for k, v in resolved_call(
                G.sigma_triplet, call,
                exclude=("N_tracers", "cosmo_overrides")).items()},
        })
        pfx = f"config/{tracer}/{label}"
        for name in ("DH_over_rs", "DM_over_rs", "DV_over_rs",
                     "DH_over_rd_fid", "DM_over_rd_fid", "DV_over_rd_fid"):
            record(out, f"{pfx}/{name}", res[name])
        record(out, f"{pfx}/cov_q", res["cov_q"])
        if "rho_DH_DM" in res:
            record(out, f"{pfx}/rho_DH_DM", res["rho_DH_DM"])
            record(out, f"{pfx}/cov_DH_DM", res["cov_DH_DM"])
    record_build_args(out, tracer, "config", _cells)


def _dump_fourier(out: Dict[str, np.ndarray], tracer: str, coords: str = "theta") -> None:
    """Fourier-space path -- where the changed desilike types actually live.

    Captures the raw ObservablesCovarianceMatrix output (C_gauss) and the
    observable's k-grid, since those are exactly what the lsstypes /
    2-D-bin-edge refactor could perturb, then the marginalized Fisher on top.

    One arm per coordinate system, keyed by its label quantity
    (core.FOURIER_QUANTITY): `fourier/` in DESI's fiducial coordinates, which
    also records the AP dilations q' the fiducial-coords Fisher is centred on,
    and `fourier_thetacoords/` in theta's.
    """
    arm = core.FOURIER_QUANTITY[coords]
    _cells = []
    cfg = core.get_tracer_config(tracer, data_release="dr1")
    N_fid = float(ntracers(tracer, "dr1"))
    for row in COSMO_GRID:
        label, N_factor = row[0], row[6]
        cosmo, _ = _sample_for(row)
        sample = {**core.PARAM_DEFAULTS, **config_space._FID, **cosmo}
        # z_eff is DERIVED here, not pinned from the yaml. Pinning it made the
        # golden blind to the entire z_eff code path: it never reached
        # _compute_z_eff_from_nz, so §36 and §37 both changed production
        # labels while the regression stayed green. The lowN/highN grid rows
        # now also exercise the N dependence (§37a), since z_eff moves with
        # the sample size.
        #
        # NOTE the config dump above deliberately does the opposite -- config
        # space pins z_eff from the DESI bundle by design (§36), so pinning
        # there IS production behaviour.
        # The LABELS' cell: thecov's windowed covariance AND the pypower
        # wmatrix on the derivatives, at the generator's own kmax. Until S128
        # this called `build_bao_likelihood` directly and inherited
        # `windowed_cov=False`, so the Fourier arm of the golden pinned the
        # UNWINDOWED forecast -- the arm S101 measured well short of DESI --
        # while the labels have been windowed since S106. It could not have
        # caught a change in the windowed covariance, which is most of what a
        # Fourier label now is. `build_prod_likelihood` is the build
        # `run_fisher` reaches through `get_bao_fisher_covariance`.
        info = fourier_space.build_prod_likelihood(
            {**sample, "N_tracers": N_factor * N_fid},
            tracer_bin=tracer, zrange=cfg["zrange"],
            area=fourier_space._resolve_area(_AREA, tracer),
            coords=coords,
        )
        _cells.append(info["build_args"])
        pfx = f"{arm}/{tracer}/{label}"
        record(out, f"{pfx}/z_eff", float(info["z_eff"]))

        # Raw desilike surfaces.
        for name, arr in info["cov_components"].items():
            record(out, f"{pfx}/cov/{name}", arr)
        observable = info["observable"]
        record(out, f"{pfx}/obs_k", np.concatenate([np.asarray(k) for k in observable.k]))
        record(out, f"{pfx}/obs_ells", np.asarray(observable.ells))
        record(out, f"{pfx}/obs_flatdata", observable.flatdata)
        record(out, f"{pfx}/lik_covariance", info["likelihood"].covariance)

        # Marginalized Fisher on the dilation parameters.
        record(out, f"{pfx}/F_q", fourier_space._q_fisher_from_bao_likelihood_info(info))

        template = info["template"]
        for name in ("DH_over_rd_fid", "DM_over_rd_fid", "DV_over_rd_fid"):
            record(out, f"{pfx}/{name}", float(getattr(template, name)))
        for name, q in sorted((info.get("coords_q") or {}).items()):
            record(out, f"{pfx}/coords_{name}", float(q))

    record_build_args(out, tracer, arm, _cells)


def cmd_dump(args: argparse.Namespace) -> int:
    out: Dict[str, np.ndarray] = {}
    tracers = args.tracers or list(TRACERS)
    for tracer in tracers:
        print(f"[dump] {tracer} config ...", flush=True)
        _dump_config(out, tracer)
        if not args.config_only:
            for coords in args.coords or core.COORDS:
                print(f"[dump] {tracer} {core.FOURIER_QUANTITY[coords]} ...", flush=True)
                _dump_fourier(out, tracer, coords)
    write_dump(out,
               "fourier / fourier_thetacoords: windowed thecov covariance + convolved "
               "derivatives (the production cell, S128) in DESI's fiducial and in "
               "theta's coordinates; config: XiSigmaGenerator bundle window",
               args.out)
    return 0


# ---------------------------------------------------------------------------
# Cross-frame check
# ---------------------------------------------------------------------------
def cmd_compare_frames(args) -> int:
    """Assert the two frames agree, WITHIN one dump.

    `compare` guards a dump against another dump, which catches a dependency
    upgrade shifting numbers. It cannot catch the two frames drifting apart,
    because it never puts them side by side -- and that is precisely what
    happened: `e77905b` (2026-08-03) routed the per-tracer footprint into
    config space and not into the Fourier path, the frames split by 12-13% at
    the fiducial on every anisotropic tracer, and nothing went red for three
    weeks while `bao/README.md` went on advertising "~1-2%".

    The two pipelines share only the cosmology mapping and the fiducial
    template; the covariance, the window and the Fisher are independent. So
    their agreement is the ONLY cross-check either one has, and it is worth an
    explicit assertion rather than a sentence in a README.
    """
    # Imported here, not at module scope: regress_report imports COSMO_GRID and
    # TRACERS from this module, so a top-level import is circular.
    from tracer_forecast_emulator.bao.regress_report import _fourier_sigmas, SIGMA_KEYS

    a = np.load(args.dump)
    tol = float(args.tol)
    print(f"cross-frame check on {args.dump}  (tol {tol:.1%}, label {args.label!r})\n")
    print(f"{'tracer':11s} {'quantity':>12s} {'config':>12s} {'fourier':>12s} {'f/c':>8s}")
    worst, n_bad, n_seen = 0.0, 0, 0
    for tracer in TRACERS:
        f = _fourier_sigmas(a, tracer, args.label)
        for q in SIGMA_KEYS:
            kc = f"config/{tracer}/{args.label}/{q}"
            if kc not in a.files or q not in f:
                continue
            c_val, f_val = float(a[kc]), float(f[q])
            if c_val == 0.0:
                continue
            ratio = f_val / c_val
            n_seen += 1
            dev = abs(ratio - 1.0)
            worst = max(worst, dev)
            bad = dev > tol
            n_bad += bad
            print(f"{tracer:11s} {q:>12s} {c_val:12.6f} {f_val:12.6f} {ratio:8.3f}"
                  f"{'   <-- FAIL' if bad else ''}")
    if not n_seen:
        print("\nNo (config, fourier) pairs found -- was the dump built --config-only?")
        return 2
    print(f"\n{n_seen - n_bad}/{n_seen} within {tol:.1%}; worst deviation {worst:.1%}")
    if n_bad:
        print("FRAMES DISAGREE. The two covariance pipelines are each other's only "
              "cross-check; do not trust either until this is explained.")
        return 1
    print("OK: the frames agree.")
    return 0


def _add_dump_args(d: argparse.ArgumentParser) -> None:
    d.add_argument("--coords", nargs="+", choices=core.COORDS, default=None,
                   help="Fourier arms to dump (default: both). A dump of one arm "
                        "is for iterating; a baseline holds both.")
    d.add_argument("--config-only", action="store_true",
                   help="skip the Fourier path (much faster smoke run)")


def _add_commands(sub) -> None:
    cf = sub.add_parser("compare-frames",
                        help="assert config and fourier agree within one dump")
    cf.add_argument("dump")
    cf.add_argument("--label", default="fid",
                    help=f"cosmology grid row; default 'fid'. One of "
                         f"{[r[0] for r in COSMO_GRID]}")
    cf.add_argument("--tol", type=float, default=0.03,
                    help="max |fourier/config - 1| before failing; default 0.03")
    cf.set_defaults(func=cmd_compare_frames)


def main() -> int:
    return cli("bao", __doc__, TRACERS, cmd_dump,
               add_dump_args=_add_dump_args, add_commands=_add_commands)


if __name__ == "__main__":
    raise SystemExit(main())
