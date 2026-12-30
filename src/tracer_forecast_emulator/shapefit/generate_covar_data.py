"""Parallel generator of ShapeFit error-emulator training data.

Maps emulator INPUTS  (N_tracers + cosmology θ, omega basis)
  to emulator OUTPUTS (the 10 targets: sigma_qiso, sigma_qap, sigma_f_sigmar,
                       sigma_m + the 6 pairwise rho_*).

Single backend: the Fourier-space pre-recon Fisher (fourier_space.run_fisher)
in the production cell, written to the `covar` quantity (util.COORDS_QUANTITY):
the thecov windowed covariance (no SSC) AND the matching window matrix on the
theory, with the template at the sampled cosmology, forecast in DESI's fiducial
coordinates, where the frozen kernels and the window are exact. Needs thecov
kernels on disk for the tracer at N=1.0 on the kmin=0.01 grid; it raises if
they are absent rather than falling back. The sampling
(constrained Latin-hypercube, or a prior-sample file via --cosmo-samples:
bao/core.InputSampler), spawn worker Pool, progress/ETA loop and the
train/test .npz writer are shared with the BAO pipeline (bao/core.py
generate_dataset); only the per-sample compute lives here.

Usage (from shapefit/, emulator env):
    LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
        ~/miniconda3/envs/emulator/bin/python generate_covar_data.py \
        --tracer-bin LRG2 --cosmo-model base --n-samples 5000 --workers 16

Notes
-----
* z_eff defaults to the per-sample n(z)-derived value (cosmology-clean);
  --z-eff pins it (sensitivity checks only). This differs from the BAO
  Fourier CLI, which pins the yaml value.
* The N_tracers box is ALWAYS util.ntracers_range (the range of N over the
  --data-release design budget, design_budget.yaml) unless --ntracers-range
  overrides it with absolute bounds, and N is drawn log-uniform over it: the box
  spans decades. Never hardcode N.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
import traceback


from tracer_forecast_emulator.shapefit import fourier_space
from tracer_forecast_emulator.shapefit.fourier_space import sf_core
from tracer_forecast_emulator.bao.core import (
    add_cosmo_samples_args,
    describe_input_sampler,
    input_sampler_from_args,
)
from tracer_forecast_emulator.bao.generation_checkpoint import (
    GenerationCheckpoint,
    add_checkpoint_args,
    finished_dataset,
    partial_path,
    run_config_from_args,
)
from tracer_forecast_emulator.util import (
    COORDS_QUANTITY,
    TRACER_TYPE_CHOICES,
    get_default_save_path,
    get_tracer_config,
    ntracers_range,
    parse_priors,
    save_dataset,
    tracer_area,
)

CONSTRAINTS = sf_core.CONSTRAINTS
COSMO_MODELS = sf_core.COSMO_MODELS
DEFAULT_PRIORS = sf_core.DEFAULT_PRIORS
PARAM_DEFAULTS = sf_core.PARAM_DEFAULTS


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate ShapeFit error-emulator training data "
                    "(cosmo + N_tracers -> sigma/rho of qiso, qap, f_sigmar, m)."
    )
    p.add_argument("--n-samples", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--save-path", type=str, default=None)
    p.add_argument("--sigma-clip", type=float, default=4.0)
    p.add_argument(
        "--workers", type=int, default=1,
        help="Number of parallel worker processes (default: 1 = serial).",
    )
    p.add_argument(
        "--maxtasksperchild", type=int, default=50,
        help="Recycle each worker after this many tasks. The covar path leaks "
             "~50 MB per accepted sample inside desilike/cosmoprimo, so "
             "long-lived workers pass 4.5 GB in 10 h and a wide pool OOMs the "
             "box on multi-hour runs. 0 disables recycling.",
    )
    p.add_argument(
        "--tracer-bin", dest="tracer_bin", type=str, default="LRG2",
        choices=TRACER_TYPE_CHOICES,
        help="DESI tracer bin key (must match tracers.yaml).",
    )
    p.add_argument(
        "--z-eff", type=float, default=None,
        help="Pin the effective redshift. Default: derived per sample from the "
             "n(z) slices with the FS Fisher weight (cosmology-clean).",
    )
    p.add_argument(
        "--zrange", type=float, nargs=2, default=None, metavar=("Z_MIN", "Z_MAX"),
        help="Redshift bin edges for the footprint volume. Defaults to "
             "tracers.yaml.",
    )
    p.add_argument(
        "--name", type=str, default=None,
        help="Tracer name prefix for saved files. Defaults to --tracer-bin.",
    )
    p.add_argument(
        "--version", type=int, default=None,
        help="Explicit version for the training_data/v{N} dir. "
             "If omitted, auto-increments.",
    )
    p.add_argument(
        "--data-release", type=str, default="dr1", choices=["dr1", "dr2"],
        help="DESI release whose survey is forecast; it also anchors the N_tracers box.",
    )
    p.add_argument(
        "--ntracers-range", type=float, nargs=2, default=None,
        metavar=("NTRACERS_LOW", "NTRACERS_HIGH"),
        help="Override the N_tracers prior with ABSOLUTE bounds. Default is "
             "util.ntracers_range: the range of N over the --data-release design budget.",
    )
    p.add_argument(
        "--priors-json", type=str, default="",
        help='JSON dict of priors, e.g. '
             '\'{"N_tracers":{"dist":"uniform","low":1e5,"high":1e7}}\'',
    )
    p.add_argument(
        "--cosmo-model", type=str, default="base", choices=list(COSMO_MODELS.keys()),
        help="Cosmology model determining which params are varied (default: base).",
    )
    add_cosmo_samples_args(p)
    p.add_argument(
        "--area", type=float, default=None,
        help="Effective survey area in deg^2, for the survey shell volume "
             "(bao core.comoving_shell_volume). "
             "Default: this TRACER's footprint (util.tracer_area), not the "
             "release's -- BGS 7473, LRG 5740, ELG 5924, QSO 7249.",
    )
    add_checkpoint_args(p)
    return p


def _quantity(args) -> str:
    """The training-data quantity segment `args` writes to."""
    return COORDS_QUANTITY["shapefit"]["fiducial"]


def _task_inputs(args):
    """(zrange, z_eff, param_defaults, area) as the generator resolves them.

    Split out of `main` together with `_backend` so the closure can build the
    exact per-sample payload the labels come from instead of a copy of it --
    the structure bao/generate_covar_data.py uses: two independent
    specifications of the same configuration drift apart silently, because each
    is individually valid.
    """
    cfg = get_tracer_config(args.tracer_bin, data_release=args.data_release)
    zrange = (tuple(args.zrange) if args.zrange is not None
              else tuple(cfg["zrange"]))
    # None -> derived per sample inside the likelihood build, per N.
    z_eff = args.z_eff
    model_params = COSMO_MODELS[args.cosmo_model]
    all_cosmo_keys = set(DEFAULT_PRIORS) - {"N_tracers"}
    fixed_keys = all_cosmo_keys - set(model_params)
    param_defaults = {k: PARAM_DEFAULTS[k] for k in fixed_keys if k in PARAM_DEFAULTS}
    # Footprint for THIS tracer, not for the release -- see main's note.
    area = (float(args.area) if args.area is not None
            else tracer_area(args.tracer_bin, args.data_release))
    return zrange, z_eff, param_defaults, area


def _backend(args, zrange, z_eff, param_defaults, area):
    """(worker_fn, make_task): the picklable worker and the per-sample task
    payload. generate_dataset routes every sample through
    worker_fn(make_task(sample)) in both the serial and parallel paths.
    (windowed, fixed_template, coords) are the production cell's."""
    make_task = lambda s: (  # noqa: E731
        s, args.tracer_bin, zrange, z_eff, param_defaults, area,
        args.data_release, True, False, "fiducial",
    )
    return fourier_space._worker_run_fisher_targets, make_task


def main() -> None:
    sys.argv = [a for a in sys.argv if a.strip()]
    args = _build_arg_parser().parse_args()

    tracer_bin_cfg = get_tracer_config(args.tracer_bin, data_release=args.data_release)
    zrange, z_eff, param_defaults, area = _task_inputs(args)

    cosmo_model = args.cosmo_model
    model_params = COSMO_MODELS[cosmo_model]

    if args.priors_json:
        priors = parse_priors(args.priors_json)
    else:
        varied_keys = ["N_tracers"] + model_params
        priors = {k: dict(DEFAULT_PRIORS[k]) for k in varied_keys}

    if args.ntracers_range is not None:
        nt_low, nt_high = args.ntracers_range
    else:
        nt_low, nt_high = ntracers_range(args.tracer_bin, args.data_release)
    priors["N_tracers"] = {"dist": "loguniform", "low": nt_low, "high": nt_high}

    constraints = {
        name: spec for name, spec in CONSTRAINTS.items()
        if all(p in model_params for p in spec["params"])
    }

    save_path = os.path.abspath(
        args.save_path if args.save_path else
        get_default_save_path(analysis="shapefit", quantity=_quantity(args),
                              cosmo_model=cosmo_model, data_release=args.data_release)
    )

    # Footprint for THIS tracer, not for the release. The area is per tracer
    # class (DESI 2024 II Table 2: BGS 7473, LRG 5740, ELG 5924, QSO 7249)
    # because priority and imaging vetoes remove different sky from different
    # samples. A uniform release area (7500) passed in explicitly would
    # override the per-tracer default build_shapefit_likelihood applies when
    # area is None. Its cost on the generated sigma, at fixed N: LRG -6..-10%,
    # ELG2 -0.4..-4.5%, QSO/BGS <0.5%. The larger area wins over the diluted
    # nbar, so the emulator would learn that DESI is MORE constraining than it
    # is, worst exactly on the LRG bins.
    worker_fn, make_task = _backend(args, zrange, z_eff, param_defaults, area)
    # Rows outside the Omega_m domain (core._check_omega_m) fail in the worker
    # and are redrawn, in both modes. A prior-sample file drawn under the same
    # constraint never produces one; its uniform rows can.
    sampler = input_sampler_from_args(args, priors, constraints)

    target_names = sf_core.emulator_target_names(args.tracer_bin, args.data_release)

    print(f"Tracer bin: {args.tracer_bin}")
    print(f"Tracer bin config: {tracer_bin_cfg}")
    print(f"Cosmo model: {cosmo_model} (varied: {model_params})")
    if param_defaults:
        print(f"Fixed params: {param_defaults}")
    print(f"N_tracers prior: [{priors['N_tracers']['low']:.3g}, "
          f"{priors['N_tracers']['high']:.3g}]")
    print("Using priors:", priors)
    if sampler.from_samples:
        print(describe_input_sampler(sampler))
    print(f"Active constraints: {list(constraints.keys())}")
    print(f"Redshift range: {zrange}, z_eff = "
          f"{'derived per sample' if z_eff is None else f'{z_eff:.3f} (pinned)'}")
    print(f"Area: {area:.3f} deg^2 ({args.data_release} footprint)")
    print("Covariance: thecov WINDOWED + convolved theory (no SSC)")
    print("Template: at the sampled cosmology")
    print(f"Coordinates: DESI's fiducial (quantity {_quantity(args)!r})")
    print(f"Target: {target_names}")
    print("Writing dataset to:", save_path)

    # Finished rows go to a partial file as they come (bao/generation_checkpoint),
    # so a killed run keeps them and --resume continues it. Built before the
    # pool starts: an existing partial file without --resume stops here.
    name = args.name if args.name is not None else args.tracer_bin
    if args.resume and not partial_path(save_path, name).exists():
        done_dir = finished_dataset(save_path, args.version, name)
        if done_dir is not None:
            print(f"--resume: {name} is already saved in {done_dir}; nothing to do.")
            return
    checkpoint = GenerationCheckpoint(
        partial_path(save_path, name),
        {**run_config_from_args(args), "target_names": target_names},
        every=args.checkpoint_every, resume=args.resume)
    print(f"Partial file: {checkpoint.path}" + (" (resuming)" if args.resume else ""))

    try:
        diagnostics = {}
        param_names, X, y = sf_core.generate_dataset(
            priors=priors,
            n_samples=args.n_samples,
            tracer_bin=args.tracer_bin,
            zrange=zrange,
            z_eff=z_eff,
            seed=args.seed,
            sigma_clip=args.sigma_clip,
            workers=args.workers,
            param_defaults=param_defaults,
            constraints=constraints,
            area=area,
            worker_fn=worker_fn,
            make_task=make_task,
            maxtasksperchild=args.maxtasksperchild or None,
            diagnostics=diagnostics,
            checkpoint=checkpoint,
            sampler=sampler,
        )
        print(f"Generated dataset with shape X={X.shape}, y={y.shape}")
        save_dataset(
            save_path=save_path,
            param_names=param_names,
            X=X,
            y=y,
            test_size=args.test_size,
            target_names=target_names,
            name=name,
            version=args.version,
            extras=diagnostics,
            metadata={"ntracers_prior": priors["N_tracers"],
                      **({"cosmo_samples": sampler.provenance}
                         if sampler.from_samples else {})},
        )
        # Only now: the dataset is on disk, so the partial file is redundant.
        checkpoint.remove()
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
