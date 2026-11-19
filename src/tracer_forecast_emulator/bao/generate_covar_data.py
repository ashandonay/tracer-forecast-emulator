"""Unified parallel generator of BAO emulator training data.

Maps emulator INPUTS  (N_tracers + cosmology θ)
  to emulator OUTPUTS (distance-error triplet σ(DH/rd), σ(DM/rd), σ(DV/rd)).

Two interchangeable backends, selected with ``--space``:

  fourier : Fourier-space single-bin Fisher with the analytic Gaussian P-space
            covariance (fourier_space.run_fisher). The 2x2 (DH/rd, DM/rd) covariance
            is converted to the σ-triplet via fourier_space._cov_to_sigma_triplet.

  config  : Config-space (ξ) Fisher with the first-principles Grieb Gaussian
            ξ-covariance (config_space.XiSigmaGenerator), the emulator σ-driver.

  lya     : the Lya forest's own forecast (bao/lya.py: auto + cross, DR1 noise,
            P_1D, HCDs, continuum fitting), for --tracer-bin Lya_QSO only. The
            forest is not a galaxy tracer, so it has neither of the above. Labels
            are at DESI's Lya z_eff = 2.33; the biases hold DR1's observed
            clustering amplitude b sigma_8(z) fixed across cosmology.

Both spaces emit per-tracer emulator targets (see core.emulator_target_names):
  isotropic (BGS; BGS+QSO for dr1): [sigma_DV_over_rd]
  anisotropic: [sigma_DH_over_rd, sigma_DM_over_rd, rho_DH_DM]
The sampling (constrained Latin-hypercube), the spawn
worker Pool, the progress/ETA loop, and the train/test .npz writer are all shared
(reused from core) — only the per-sample compute differs by space and lives
in its own module (core for fourier, config_space for config).

Usage (from bao/, emulator env):
    LD_LIBRARY_PATH=~/miniconda3/envs/emulator/lib:$LD_LIBRARY_PATH \
        ~/miniconda3/envs/emulator/bin/python generate_covar_data.py \
        --space config --tracer-bin LRG2 --cosmo-model base \
        --n-samples 5000 --workers 16

Notes
-----
* ``--space config`` survey geometry (window + footprint area) is frame-fixed by
  the DESI DR1 bundle, so ``--area`` and ``--nz-slices-path`` apply to the
  fourier backend only (the config backend uses its own fixed DR1 frame).
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import argparse
import sys
import traceback


from tracer_forecast_emulator.bao.core import (
    CONSTRAINTS,
    COSMO_MODELS,
    DEFAULT_PRIORS,
    FOURIER_QUANTITY,
    PARAM_DEFAULTS,
    emulator_target_names,
    generate_dataset,
    InputSampler,
    LABEL_KMAX_COV,
)
from tracer_forecast_emulator.bao.generation_checkpoint import (
    GenerationCheckpoint,
    add_checkpoint_args,
    finished_dataset,
    partial_path,
    run_config_from_args,
)
from tracer_forecast_emulator.util import (
    TRACER_TYPE_CHOICES,
    get_default_save_path,
    get_tracer_config,
    ntracers_range,
    parse_priors,
    save_dataset,
)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate BAO emulator training data (cosmo + N_tracers -> "
                    "distance-error triplet) in Fourier or config space."
    )
    p.add_argument(
        "--space",
        choices=["fourier", "config", "lya"],
        default="fourier",
        help="Covariance backend: 'fourier' (analytic P-space Gaussian Fisher), "
             "'config' (first-principles Grieb ξ-space Fisher), or 'lya' (the Lya "
             "forest's forecast, bao/lya.py; --tracer-bin Lya_QSO).",
    )
    p.add_argument(
        "--windowed", action=argparse.BooleanOptionalAction, default=True,
        help="--space fourier only: build the covariance from the cached thecov "
             "survey kernels instead of desilike's unwindowed one. ON BY "
             "DEFAULT; pass --no-windowed for the unwindowed forecast. This is "
             "the arm S101 measured at 0.88-1.23 of DESI (the 0.72-0.85 it "
             "is recorded against is CONFIG-space Grieb, not the unwindowed "
             "Fourier arm -- S106 states the pairing), and it carries "
             "N_tracers through the S122 block rescale. Needs a BAO-grid kernel per tracer (kmax 0.30) and "
             "costs ~9 s and 3.3-6.5 GB per sample per worker.\n"
             "The default is ON because the labels are written to the quantity "
             "segment of --coords, so BOTH arms land in the same directory -- while "
             "util.get_pipeline's Fourier eval quantities always apply the "
             "window. Defaulting off meant the common call produced labels the "
             "matching eval misread, with nothing raising (#16).")
    p.add_argument(
        "--kmax-cov", type=float, default=LABEL_KMAX_COV,
        help="Fourier covariance kmax. MUST match the cached kernels' grid "
             "(BAO kernels are kmin0.01_kmax0.3): the staleness guard responds "
             "to a mismatch by RECOMPUTING, which silently burns hours.")
    p.add_argument(
        "--coords", choices=["theta", "fiducial"], default=None,
        help="--space fourier: the coordinates the forecast is made in "
             "(core.COORDS, bao/§135). 'fiducial' forecasts theta in DESI's "
             "fiducial coordinates, where the frozen thecov kernels are exact, with "
             "theta's spectrum AP-remapped in; the cosmology still varies. "
             "Written under the 'fourier' quantity "
             "(core.FOURIER_QUANTITY), which train/eval select by --quantity. "
             "DEFAULT: 'fiducial' for the windowed forecast, 'theta' for the paths "
             "fiducial coordinates do not cover (--no-windowed, --nz-slices-path, "
             "--fixed-template, Lya_QSO), which write to 'fourier_thetacoords'. "
             "Pass --coords theta for theta-coordinate windowed labels.")
    p.add_argument(
        "--fixed-template", action="store_true",
        help="Label with the measurement DESI's pipeline would make of each sampled "
             "universe: DESI's fiducial template fitted to the truth, Table 5's α box "
             "(bao/§127). Off by default: far from the fiducial that analysis fails "
             "to fit or loses the BAO. Also saves fit_chi2_min / fit_alpha_bias_*.")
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
        help="Recycle each worker after this many tasks; 0 disables it. The "
             "covar path leaks ~50 MB per accepted sample inside "
             "desilike/cosmoprimo, which OOM'd the box overnight (2026-07-29). "
             "It is a genuine trade: recycling caps that accumulation, and pays "
             "for it by DISCARDING the worker's 3.3-6.5 GB kernel geometry so "
             "the next task re-pays the ~25 s cold load. S109 measured 4 "
             "tasks/child at 21%% slower than no recycling, with ~0.6 GB less "
             "peak RSS -- consistent with the leak, on a run far too short "
             "(~13 tasks per worker) to say anything about a production one. "
             "50 is a hedge, not an optimum: high enough that the cold load is "
             "amortised, low enough to bound the leak over thousands of "
             "samples. Set --workers from RAM (~3.8 GB per worker on LRG2, more "
             "on ELG2 and QSO whose kernels are larger), and WATCH RSS on the "
             "first long run -- nothing has measured it past a few minutes.",
    )
    p.add_argument(
        "--tracer-bin", dest="tracer_bin", type=str, default="LRG2",
        choices=TRACER_TYPE_CHOICES,
        help="DESI tracer bin key (must match tracers.yaml).",
    )
    p.add_argument(
        "--z-eff", type=float, default=None,
        help="Pin the effective redshift (both spaces). If omitted, z_eff is "
             "derived per sample from the n(z) slices at that sample's "
             "N_tracers, in DESI's fiducial frame (DESI 2024 III Eq. 2.1; "
             "shapefit/§159).",
    )
    p.add_argument(
        "--zrange", type=float, nargs=2, default=None, metavar=("Z_MIN", "Z_MAX"),
        help="Redshift bin edges for the footprint volume. fourier only.",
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
        help="DESI release whose 'passed' counts anchor the N_tracers box "
             "(box = util.ntracers_range over that release's design budget, design_budget.yaml).",
    )
    p.add_argument(
        "--ntracers-range", type=float, nargs=2, default=None,
        metavar=("NTRACERS_LOW", "NTRACERS_HIGH"),
        help="Override the N_tracers prior with ABSOLUTE bounds. Default is "
             "util.ntracers_range: the range of N over the --data-release design budget.",
    )
    p.add_argument(
        "--ntracers-dist", choices=("uniform", "loguniform"), default="loguniform",
        help="How N_tracers is spread over its box. 'loguniform' (default) gives "
             "every decade the same number of rows; the design box spans several "
             "decades, where uniform puts nearly all rows in the top one.",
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
    p.add_argument(
        "--cosmo-samples", type=str, default=None, metavar="NPZ",
        help="Draw the cosmology parameters from this file of prior samples "
             "(an .npz with `samples` and a JSON `metadata` naming its "
             "`param_names`, e.g. bedcosmo's tempered DR1 prior chains) instead "
             "of the prior box. N_tracers is still a Latin hypercube over its "
             "box. Its path, sha256 and metadata are written to "
             "{name}_meta.json.",
    )
    p.add_argument(
        "--cosmo-uniform-fraction", type=float, default=0.0,
        help="With --cosmo-samples: the fraction of rows drawn uniformly "
             "(over --cosmo-uniform-box) instead, so the prior's tails stay "
             "covered. Recorded per row as `from_cosmo_samples`.",
    )
    p.add_argument(
        "--cosmo-uniform-box", choices=("prior", "samples"), default="prior",
        help="Where the uniform rows are drawn: 'prior' (default), the model's "
             "prior box and constraints -- the support bedcosmo's prior samples "
             "from, so the emulator covers every cosmology it can draw -- or "
             "'samples', the samples' own range (see --cosmo-uniform-quantile).",
    )
    p.add_argument(
        "--cosmo-uniform-quantile", type=float, default=0.0,
        help="With --cosmo-uniform-box samples: the uniform box is the samples' "
             "[q, 1-q] quantile range per parameter (default 0: their full "
             "extent, set by a few extreme chain draws).",
    )
    p.add_argument(
        "--area", type=float, default=None,
        help="Effective survey area in deg^2 (fourier only; config is fixed by "
             "the DR1 bundle footprint). Default: resolved PER TRACER from "
             "tracers.yaml (DESI 2024 II Table 2). The old hard-coded 14000.0 "
             "was ~2.4x the LRG footprint and split the two frames by 12-13%%.",
    )
    p.add_argument(
        "--nz-slices-path", type=str, default=None,
        help="Optional parsed *_nz_slices.csv for redshift-sliced Fisher info "
             "(fourier only).",
    )
    add_checkpoint_args(p)
    return p


def _fiducial_coords_supported(args) -> bool:
    """Whether `core.build_bao_likelihood(coords='fiducial')` is built for
    `args`: the windowed, unsliced, free-template Fourier forecast of a
    galaxy/QSO bin."""
    return (args.space == "fourier" and bool(args.windowed) and not args.nz_slices_path
            and not args.fixed_template and args.tracer_bin != "Lya_QSO")


def _resolve_coords(args) -> None:
    """Fill in `args.coords` when --coords was not given: 'fiducial' wherever
    `_fiducial_coords_supported`, 'theta' elsewhere. The choice picks the
    quantity segment the labels are written to (`_quantity`), so the default
    never mislabels a dataset. Idempotent; `_task_inputs` and `_backend` both
    call it, so a caller of either gets resolved coordinates."""
    if args.coords is None:
        args.coords = "fiducial" if _fiducial_coords_supported(args) else "theta"


def _quantity(args) -> str:
    """The training-data quantity segment `args` writes to: `config`, `lya`, or
    the Fourier coordinate system's (core.FOURIER_QUANTITY)."""
    _resolve_coords(args)
    return FOURIER_QUANTITY[args.coords] if args.space == "fourier" else args.space


def _task_inputs(args):
    """(zrange, z_eff, param_defaults) as the generator resolves them from `args`.

    Split out of `main` together with `_backend` so the closure test can build
    the exact per-sample payload the labels come from, instead of a copy of it.
    Also resolves `args.coords` (`_resolve_coords`).
    """
    _resolve_coords(args)
    if args.space == "lya":
        # The forest has no galaxy-path tracer config (tracers.yaml marks it
        # unsupported); its redshifts come from the vendored DR1 tables.
        zrange = None
    else:
        tracer_bin_cfg = get_tracer_config(args.tracer_bin, data_release=args.data_release)
        zrange = tuple(args.zrange) if args.zrange is not None else tuple(tracer_bin_cfg["zrange"])
    # None -> derived per sample inside the likelihood build (shapefit/§159).
    # This defaulted to tracers.yaml, which pinned z_eff at DR1's density for
    # every design point and silently discarded its N_tracers dependence.
    z_eff = args.z_eff
    model_params = COSMO_MODELS[args.cosmo_model]
    all_cosmo_keys = {"Om", "Ok", "w0", "wa", "hrdrag"}
    fixed_keys = all_cosmo_keys - set(model_params)
    param_defaults = {k: PARAM_DEFAULTS[k] for k in fixed_keys if k in PARAM_DEFAULTS}
    return zrange, z_eff, param_defaults


def _backend(args, zrange, z_eff, param_defaults):
    """(worker_fn, make_task): the picklable worker for `args.space` and the
    per-sample task payload. generate_dataset routes every sample through
    worker_fn(make_task(sample)) in both the serial and parallel paths."""
    _resolve_coords(args)
    if args.space == "lya":
        if args.tracer_bin != "Lya_QSO" or args.data_release != "dr1":
            raise SystemExit("--space lya is the DR1 Lya_QSO forecast: pass --tracer-bin Lya_QSO "
                             "--data-release dr1")
        from tracer_forecast_emulator.bao import lya
        make_task = lambda s: (s, param_defaults)  # noqa: E731
        return lya._worker_lya_sigma, make_task
    if args.space == "fourier":
        from tracer_forecast_emulator.bao import fourier_space
        if args.windowed and args.nz_slices_path:
            # `run_fisher` raises on this pairing, but only once a worker has
            # already been spawned and a sample dispatched -- fail here instead.
            # Reachable without --windowed since it became the default, so the
            # message has to name the opt-out rather than assume it was asked
            # for: the alternative is resolving it to False on the caller's
            # behalf, which is the silent-unwindowed-labels bug again.
            raise SystemExit(
                "--windowed and --nz-slices-path are mutually exclusive: the "
                "sliced-n(z) path has no windowing support, and would return "
                "an UNWINDOWED forecast under a windowed-looking call. "
                "Windowing is ON by default -- pass --no-windowed to use the "
                "sliced-n(z) path, and expect unwindowed labels in fourier/.")
        make_task = lambda s: (  # noqa: E731
            s, args.tracer_bin, zrange, z_eff, param_defaults, args.area,
            args.nz_slices_path, args.data_release, args.windowed,
            args.kmax_cov, args.fixed_template, args.coords,
        )
        return fourier_space._worker_run_fisher_sigma, make_task
    from tracer_forecast_emulator.bao import config_space
    # Fail before any worker spawns: inside the pool every sample would raise and
    # be counted as a failure while the loop keeps drawing.
    config_space._require_dr1(args.data_release, "--space config")
    tracer = args.tracer_bin
    make_task = lambda s: (s, tracer, args.data_release, z_eff, args.fixed_template)  # noqa: E731
    return config_space._worker_xi_sigma, make_task


def main() -> None:
    sys.argv = [a for a in sys.argv if a.strip()]
    args = _build_arg_parser().parse_args()

    tracer_bin_cfg = (None if args.space == "lya" else
                      get_tracer_config(args.tracer_bin, data_release=args.data_release))
    zrange, z_eff, param_defaults = _task_inputs(args)

    cosmo_model = args.cosmo_model
    model_params = COSMO_MODELS[cosmo_model]

    # Priors: N_tracers + the varied cosmology params for this model.
    if args.priors_json:
        priors = parse_priors(args.priors_json)
    else:
        varied_keys = ["N_tracers"] + model_params
        priors = {k: dict(DEFAULT_PRIORS[k]) for k in varied_keys}

    if args.ntracers_range is not None:
        nt_low, nt_high = args.ntracers_range
    else:
        nt_low, nt_high = ntracers_range(args.tracer_bin, args.data_release)
    priors["N_tracers"] = {"dist": args.ntracers_dist, "low": nt_low, "high": nt_high}
    if args.ntracers_dist == "loguniform" and not 0.0 < nt_low < nt_high:
        raise SystemExit(f"--ntracers-dist loguniform needs 0 < low < high, got [{nt_low}, {nt_high}]")

    constraints = {
        name: spec for name, spec in CONSTRAINTS.items()
        if all(p in model_params for p in spec["params"])
    }

    if args.coords == "fiducial" and not _fiducial_coords_supported(args):
        raise SystemExit("--coords fiducial needs --space fourier with windowing, "
                         "without --nz-slices-path or --fixed-template, and a "
                         "galaxy/QSO tracer bin (not Lya_QSO)")
    # Same σ-triplet contract, different numbers: each coordinate system is its
    # own quantity, so the two never share a version directory.
    quantity = _quantity(args)
    save_path = os.path.abspath(
        args.save_path if args.save_path else
        get_default_save_path(analysis="bao", quantity=quantity,
                              cosmo_model=cosmo_model, data_release=args.data_release)
    )

    worker_fn, make_task = _backend(args, zrange, z_eff, param_defaults)

    if not args.cosmo_samples and (args.cosmo_uniform_fraction or args.cosmo_uniform_quantile):
        raise SystemExit("--cosmo-uniform-fraction/--cosmo-uniform-quantile need --cosmo-samples")
    sampler = InputSampler(
        priors, constraints, seed=args.seed, sigma_clip=args.sigma_clip,
        samples_path=args.cosmo_samples, uniform_fraction=args.cosmo_uniform_fraction,
        uniform_box=args.cosmo_uniform_box, box_quantile=args.cosmo_uniform_quantile)

    target_names = emulator_target_names(args.tracer_bin, args.data_release)

    print(f"Space: {args.space}")
    print(f"Tracer bin: {args.tracer_bin}")
    print(f"Tracer bin config: {tracer_bin_cfg}")
    print(f"Cosmo model: {cosmo_model} (varied: {model_params})")
    if param_defaults:
        print(f"Fixed params: {param_defaults}")
    print(f"N_tracers prior: {priors['N_tracers']['dist']} "
          f"[{priors['N_tracers']['low']:.3g}, {priors['N_tracers']['high']:.3g}]")
    print("Using priors:", priors)
    if sampler.from_samples:
        print(f"Cosmology from samples: {sampler.provenance['path']} "
              f"({sampler.provenance['n_rows']} rows, "
              f"{sampler.uniform_fraction:.0%} uniform over the "
              f"{sampler.provenance['uniform_box']} box "
              f"{sampler.provenance['bounding_box']})")
    print(f"Active constraints: {list(constraints.keys())}")
    if args.space == "fourier":
        print(f"Redshift range: {zrange}, z_eff = "
              f"{'derived per sample' if z_eff is None else f'{z_eff:.3f} (pinned)'}")
        print(f"Area: "
          f"{'per-tracer from tracers.yaml' if args.area is None else f'{args.area:.3f} deg^2'}")
        if args.nz_slices_path:
            print(f"Using n(z) slices: {args.nz_slices_path}")
        cov_desc = (f"WINDOWED (thecov kernels, kmax {args.kmax_cov:g})"
                    if args.windowed else "unwindowed (desilike)")
        print(f"Covariance: {cov_desc}")
        print(f"Coordinates: {args.coords}")
    elif args.space == "lya":
        print("Lya: bao/lya.py DR1 forecast at z_eff = 2.33, biases at fixed b sigma_8(z)")
    else:
        print("Config space: survey frame (window + area) fixed by the DESI DR1 "
              "bundle; z_eff "
              f"{'derived per sample' if z_eff is None else f'{z_eff:.3f} (pinned)'}.")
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
        param_names, X, y = generate_dataset(
            priors=priors,
            n_samples=args.n_samples,
            tracer_bin=args.tracer_bin,
            zrange=zrange,
            z_eff=z_eff,
            seed=args.seed,
            sigma_clip=args.sigma_clip,
            workers=args.workers,
            maxtasksperchild=args.maxtasksperchild or None,
            param_defaults=param_defaults,
            constraints=constraints,
            area=args.area,
            nz_slices_path=args.nz_slices_path,
            worker_fn=worker_fn,
            make_task=make_task,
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
