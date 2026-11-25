"""ShapeFit labels in DESI's fiducial coordinates, as bao's are.

`generate_covar_data --coords`: fiducial coordinates by default wherever they
are built (the windowed cell with the template at theta), theta elsewhere, and
an explicit `--coords fiducial` on such a path refused before any worker runs.
The coordinates choose the quantity segment the labels are written to
(`covar` / `covar_thetacoords`), so a wrong default would put a dataset in the
wrong folder without anything raising.

The builder refuses fiducial coordinates without the windowed cell, and at the
fiducial cosmology the two coordinate systems are the same forecast.
"""
import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

pytest.importorskip(
    "desilike",
    reason="needs the emulator env (~/miniconda3/envs/emulator/bin/python)",
)

from tracer_forecast_emulator import util  # noqa: E402
from tracer_forecast_emulator.shapefit import core as sf_core  # noqa: E402
from tracer_forecast_emulator.shapefit import generate_covar_data as g  # noqa: E402

# (extra CLI arguments, resolved coords, quantity). Stated, not derived.
CASES = [
    ((), "fiducial", "covar"),
    (("--coords", "theta"), "theta", "covar_thetacoords"),
    (("--coords", "fiducial"), "fiducial", "covar"),
    (("--no-windowed",), "theta", "covar_thetacoords"),
    (("--fixed-template",), "theta", "covar_thetacoords"),
]


def _args(*extra):
    return g._build_arg_parser().parse_args(["--tracer-bin", "LRG2", *extra])


def test_quantity_names():
    # Stated, not derived: these are directory names on disk and in bedcosmo's
    # emulators.yaml.
    assert util.COORDS_QUANTITY["shapefit"] == {"theta": "covar_thetacoords",
                                               "fiducial": "covar"}
    assert util.quantity_coords("shapefit", "covar") == "fiducial"
    assert util.quantity_coords("shapefit", "covar_thetacoords") == "theta"
    assert util.quantity_coords("shapefit", "mean") is None
    assert util.FORECAST_QUANTITIES["shapefit"] == ("covar_thetacoords", "covar")


@pytest.mark.parametrize("extra, coords, quantity", CASES)
def test_default_coords_and_quantity(extra, coords, quantity):
    args = _args(*extra)
    assert g._quantity(args) == quantity
    assert args.coords == coords


def test_backend_resolves_coords_without_task_inputs():
    # `_backend` builds the task tuple; a caller that skips `_task_inputs`
    # must still ship resolved coordinates, not None.
    args = _args()
    _, make_task = g._backend(args, (0.6, 0.8), None, {}, 5740.0)
    assert make_task({"N_tracers": 1.0})[9] == "fiducial"


@pytest.mark.parametrize("extra", [("--no-windowed",), ("--fixed-template",)])
def test_explicit_fiducial_refused_where_not_built(extra):
    args = _args(*extra, "--coords", "fiducial")
    with pytest.raises(SystemExit, match="--coords fiducial needs"):
        g._backend(args, (0.6, 0.8), None, {}, 5740.0)


@pytest.mark.parametrize("kwargs", [
    dict(),                                          # unwindowed
    dict(windowed_cov=True, wmatrix=object(), cov_params={"qiso": 1.0}),
    dict(windowed_cov=True, wmatrix=object(), cov_override=[[1.0]]),
])
def test_builder_refuses_fiducial_coords_outside_the_windowed_cell(kwargs):
    # Must raise before any forecast is built.
    theta = sf_core._to_shapefit_cosmo_params(
        {**sf_core.PARAM_DEFAULTS, **sf_core.FIDUCIAL_SAMPLE})
    with pytest.raises(ValueError, match="coords='fiducial' needs"):
        sf_core.build_shapefit_likelihood(
            N_tracers=1e6, theta_cosmo=theta, tracer_bin="LRG2",
            coords="fiducial", **kwargs)


def test_dilation_is_one_at_the_fiducial():
    from desilike.theories.primordial_cosmology import get_cosmo
    theta = sf_core._to_shapefit_cosmo_params(
        {**sf_core.PARAM_DEFAULTS, **sf_core.FIDUCIAL_SAMPLE})
    q = sf_core.fiducial_dilation(get_cosmo(("DESI", dict(theta))), 0.7)
    assert q["qiso"] == pytest.approx(1.0, abs=1e-12)
    assert q["qap"] == pytest.approx(1.0, abs=1e-12)


def test_mean_convention_is_the_template_map_at_the_fiducial():
    """At the fiducial the template IS DESI's, so the map to the mean labels'
    quantities is the identity on the q's and the template's own (f_sigmar, m)."""
    from desilike.theories.primordial_cosmology import get_cosmo
    theta = sf_core._to_shapefit_cosmo_params(
        {**sf_core.PARAM_DEFAULTS, **sf_core.FIDUCIAL_SAMPLE})
    conv = sf_core.mean_convention(theta, get_cosmo(("DESI", dict(theta))), "LRG2", 0.7059)
    # 1e-7-level: the extractor's own 'DESI' fiducial against FIDUCIAL_SAMPLE's
    # explicit parameters.
    assert conv["qiso"] == pytest.approx(1.0, abs=1e-6)
    assert conv["qap"] == pytest.approx(1.0, abs=1e-6)
    assert conv["m"] == pytest.approx(0.0, abs=1e-5)
    assert conv["j_m"] == pytest.approx(1.0, abs=1e-12)


def test_to_mean_basis_jacobian_is_the_reduction_jacobian():
    """`_sf_fisher_reduction` linearises `to_mean_basis`; check the f_sigmar row
    against a finite difference of the exact map."""
    import numpy as np
    from tracer_forecast_emulator.shapefit import fourier_space as fs
    info = {"to_mean": {"qiso": 1.3, "qap": 0.9, "f_sigmar": 0.7, "m": 0.2, "j_m": 0.95}}
    h = 1e-6
    f0 = fs.to_mean_basis(1.0, 1.0, 1.0, 0.0, info)
    d_df = (fs.to_mean_basis(1.0, 1.0, 1.0 + h, 0.0, info)[2] - f0[2]) / h
    d_dm = (fs.to_mean_basis(1.0, 1.0, 1.0, h, info)[2] - f0[2]) / h
    from tracer_forecast_emulator.shapefit import desi_reference as dr
    assert d_df == pytest.approx(0.7, rel=1e-5)
    assert d_dm == pytest.approx(dr._SF_DM_COEFF * 0.95 * 0.7, rel=1e-5)
    assert (fs.to_mean_basis(1.0, 1.0, 1.0, h, info)[3] - f0[3]) / h == pytest.approx(0.95)
    assert np.allclose([f0[0], f0[1]], [1.3, 0.9])


@pytest.mark.slow
def test_fiducial_coords_equal_theta_coords_at_the_fiducial():
    """At the fiducial cosmology q' = 1: both coordinate systems are one forecast."""
    from tracer_forecast_emulator.shapefit import fourier_space as fs
    from tracer_forecast_emulator.util import ntracers
    sample = {**sf_core.FIDUCIAL_SAMPLE, "N_tracers": float(ntracers("LRG2", "dr1"))}
    a = fs.run_fisher(sample, tracer_bin="LRG2", coords="theta")
    b = fs.run_fisher(sample, tracer_bin="LRG2", coords="fiducial")
    for name in fs.TARGET_NAMES:
        assert b[name] == pytest.approx(a[name], rel=1e-10, abs=1e-12), name
