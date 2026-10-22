"""The ShapeFit closure test must run the computation the training labels come from.

The closure compares our DR1 sigma against DESI's published compressed
constraints (`desi_reference`). Until S161 every arm of it went through
`compare_to_desi.our_forecast`, which makes its OWN `build_shapefit_likelihood`
call and re-specifies the configuration through three arguments the caller has to
remember:

  * `theory="kaiser"` by default, where the labels are REPT (S22) -- Kaiser
    under-reports sigma by 1.6-2.1x and inverts two rho signs (S15/S16);
  * `windowed=False` by default, where the labels are windowed (S151);
  * `wmatrix=None`, which pairs a windowed covariance with UNCONVOLVED
    derivatives -- S149's worst corner, D_J 1.572 against 0.828.

That is the shape of bao/§123, which cost the BAO closure months of scoring a
different quantity from the labels; `tests/bao/test_closure_matches_labels.py`
pins its fix. `desi_reference._prod_covar_targets` is the ShapeFit equivalent of
bao's `_prod_fourier_targets`: it builds `generate_covar_data`'s task from the
generator's own defaults and runs the body of the label worker.

Two tests hold that in place:

  1. wiring (fast, no forecast): what reaches the label worker from the closure
     equals what reaches it from the generator's default task, and matches
     independently stated expectations;
  2. numbers (slow): closure targets == label targets, bit for bit, at the
     fiducial.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "shapefit"))

pytest.importorskip(
    "desilike",
    reason="needs the emulator env (~/miniconda3/envs/emulator/bin/python)",
)

TRACERS = ["BGS", "LRG1", "LRG2", "LRG3", "ELG2", "QSO"]

# Stated here, not imported from the code under test: the point is to notice
# when the generator's production cell CHANGES, even if the closure follows it.
EXPECTED_WINDOWED = True
EXPECTED_FIXED_TEMPLATE = False
EXPECTED_DERIVED_Z_EFF = None      # derived per sample, per N (S159)
EXPECTED_DATA_RELEASE = "dr1"


def _generator_task(tracer):
    """The task `generate_covar_data --tracer-bin <tracer>` builds for a sample
    at DR1's N and the fiducial -- from the generator's PURE defaults, so a
    closure that overrode one would diverge."""
    from tracer_forecast_emulator.shapefit import core as sf_core
    from tracer_forecast_emulator.shapefit import generate_covar_data as gcd
    from util import ntracers

    args = gcd._build_arg_parser().parse_args(["--tracer-bin", tracer])
    zrange, z_eff, param_defaults, area = gcd._task_inputs(args)
    _, make_task = gcd._backend(args, zrange, z_eff, param_defaults, area)
    # Only the VARIED parameters, as the Latin hypercube draws them: w0 and wa
    # ride in the task's own `param_defaults` element and are merged inside
    # `run_fisher`. Putting them in the sample here would make this helper agree
    # with a closure that did the same thing, which is the opposite of the point.
    sample = {**sf_core.FIDUCIAL_SAMPLE,
              "N_tracers": float(ntracers(tracer, EXPECTED_DATA_RELEASE))}
    return make_task(sample)


@pytest.mark.parametrize("tracer", TRACERS)
def test_closure_task_is_the_generator_task(tracer):
    """`_label_task` must reproduce the generator's payload element for element."""
    from tracer_forecast_emulator.shapefit import desi_reference as dr

    closure = dr._label_task(tracer)
    generator = _generator_task(tracer)

    assert len(closure) == len(generator)
    for i, (c, g) in enumerate(zip(closure, generator)):
        if isinstance(c, dict):
            assert set(c) == set(g), f"element {i}: keys differ"
            for k in c:
                assert c[k] == pytest.approx(g[k]), f"element {i}[{k}]"
        else:
            assert c == g, f"element {i}: {c!r} != {g!r}"


@pytest.mark.parametrize("tracer", TRACERS)
def test_generator_cell_is_what_the_closure_claims(tracer):
    """The production cell itself, against expectations stated above.

    This fails when the generator's defaults move even though the closure still
    follows them -- deliberately, because such a move redefines what every
    published comparison means.
    """
    from tracer_forecast_emulator.shapefit import desi_reference as dr
    from util import ntracers, tracer_area, get_tracer_config

    (sample, tracer_bin, zrange, z_eff, param_defaults, area,
     data_release, windowed, fixed_template) = dr._label_task(tracer)

    assert tracer_bin == tracer
    assert windowed is EXPECTED_WINDOWED
    assert fixed_template is EXPECTED_FIXED_TEMPLATE
    assert z_eff is EXPECTED_DERIVED_Z_EFF
    assert data_release == EXPECTED_DATA_RELEASE
    # Per-tracer footprint, not the release's (S54).
    assert area == pytest.approx(tracer_area(tracer, EXPECTED_DATA_RELEASE))
    assert zrange == tuple(get_tracer_config(
        tracer, data_release=EXPECTED_DATA_RELEASE)["zrange"])
    assert sample["N_tracers"] == pytest.approx(
        float(ntracers(tracer, EXPECTED_DATA_RELEASE)))


def test_label_task_cosmology_resolves_like_the_mcmc():
    """One resolver for the cosmology, shared with mcmc.cosmology -- so the
    Fisher, the chains and the closure cannot sit at different points."""
    from tracer_forecast_emulator.shapefit import desi_reference as dr
    from tracer_forecast_emulator.shapefit import mcmc as sf_mcmc

    fid = dr._label_task("LRG2")[0]
    at_map = dr._label_task("LRG2", cosmology="dr1_map")[0]
    for key, value in sf_mcmc.cosmology("fiducial").items():
        assert fid[key] == pytest.approx(value)
    for key, value in dr.dr1_bestfit_cosmology().items():
        assert at_map[key] == pytest.approx(value)
    assert fid["omega_cdm"] != pytest.approx(at_map["omega_cdm"])


@pytest.mark.slow
@pytest.mark.parametrize("tracer", ["LRG2", "ELG2"])
def test_closure_targets_equal_label_targets(tracer):
    """The numbers: the closure's sigma/rho ARE the label worker's, bit for bit.

    `our_forecast` at the production cell must agree too -- it is what every
    comparison figure draws -- but it agrees only when the caller passes all
    three arguments, which is the failure this test exists to catch.
    """
    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
    from tracer_forecast_emulator.shapefit import desi_reference as dr
    from tracer_forecast_emulator.shapefit import fourier_space, window_matrix

    from_closure = dr._prod_covar_targets(tracer)
    sample, target_vals, tb = fourier_space._worker_run_fisher_targets(
        _generator_task(tracer))[:3]
    assert tb is None, tb
    from_labels = dict(zip(fourier_space.TARGET_NAMES, target_vals))

    for name in fourier_space.TARGET_NAMES:
        assert from_closure[name] == from_labels[name], name

    forecast = ctd.our_forecast(tracer, theory="rept", windowed=True,
                                wmatrix=window_matrix.fit_wmatrix(tracer))
    for name in fourier_space.TARGET_NAMES:
        assert forecast["targets"][name] == pytest.approx(
            from_labels[name], rel=1e-9, abs=1e-12), name


def test_builder_refuses_a_half_set_window_pair():
    """S163: `build_shapefit_likelihood` refuses a covariance and derivatives
    describing different observables, as bao/core.py has since bao/§127g.

    Cheap because it must raise BEFORE any forecast is built.
    """
    from tracer_forecast_emulator.shapefit import core as sf_core

    theta = sf_core._to_shapefit_cosmo_params(
        {**sf_core.PARAM_DEFAULTS, **sf_core.FIDUCIAL_SAMPLE})
    with pytest.raises(ValueError, match="must be set together"):
        sf_core.build_shapefit_likelihood(
            N_tracers=1e6, theta_cosmo=theta, tracer_bin="LRG2",
            windowed_cov=True)          # windowed covariance, bare derivatives
    with pytest.raises(ValueError, match="must be set together"):
        sf_core.build_shapefit_likelihood(
            N_tracers=1e6, theta_cosmo=theta, tracer_bin="LRG2",
            wmatrix=object())           # the mirror corner


def test_theory_suffix_names_the_corner_it_builds():
    """The CLI cannot spell the old `+windowed`, which read like the production
    cell while building S149's worst corner."""
    from tracer_forecast_emulator.shapefit import comparison_plots as cp

    assert cp._split_theory("rept+windowedcov") == ("rept", True)
    assert cp._split_theory("rept") == ("rept", False)
    # the retired spelling is no longer a suffix, so it stays part of the name
    # and reaches our_forecast's validator instead of silently switching cells
    assert cp._split_theory("rept+windowed") == ("rept+windowed", False)


@pytest.mark.slow
def test_half_windowed_is_not_the_production_cell():
    """`--theory rept+windowed` builds the covariance-only cell (S149's worst
    corner). It is a legitimate diagnostic and NOT the labels; if the two ever
    coincide, the warning in comparison_plots.main is wrong and the series
    crossing it belongs to has collapsed.
    """
    from tracer_forecast_emulator.shapefit import compare_to_desi as ctd
    from tracer_forecast_emulator.shapefit import desi_reference as dr
    from tracer_forecast_emulator.shapefit import fourier_space

    labels = dr._prod_covar_targets("LRG2")
    half = ctd.our_forecast("LRG2", theory="rept", windowed=True,
                            allow_mixed_window=True)["targets"]
    assert any(half[n] != pytest.approx(labels[n], rel=1e-6)
               for n in fourier_space.TARGET_NAMES[:4])
