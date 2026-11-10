"""`build_bao_likelihood(coords='fiducial')` (bao/§135, §137): the forecast in
DESI's fiducial coordinates with theta's spectrum AP-remapped in.

The pieces are checked against closed forms. The assembled forecast is scored
against references rebuilt at theta by `fid_frame_check.py score` (bao/§137,
§139), which needs thecov kernels and windows at off-fiducial points.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
# Repo root only, for `import util` (see test_fourier_eval_windowed.py).
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tracer_forecast_emulator.bao import core  # noqa: E402

K = np.arange(0.0125, 0.3, 0.005)


def test_remap_is_identity_at_unit_dilation():
    poles = np.array([1e4 * np.exp(-K / 0.1), 3e3 * np.exp(-K / 0.1), 5e2 * K])
    out = core.ap_remap_poles(K, poles, 1.0, 1.0)
    np.testing.assert_allclose(out, poles, rtol=1e-12, atol=1e-9)


def test_isotropic_dilation_of_a_linear_spectrum():
    # P(k) = k, monopole only: P_obs(k) = P(k/a) / a^3 = k a^-4. Linear in k, so
    # the interpolation (and the extrapolation past the grid) is exact.
    a = 0.9
    poles = np.array([K, np.zeros_like(K), np.zeros_like(K)])
    out = core.ap_remap_poles(K, poles, a, a)
    np.testing.assert_allclose(out[0], K * a ** -4, rtol=1e-10)
    np.testing.assert_allclose(out[1:], 0.0, atol=1e-12)


def test_dilation_is_one_at_the_fiducial():
    theta, _ = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    cosmo = core.get_cosmo(("DESI", dict(theta)))
    qpar, qper = core.fiducial_frame_dilation(cosmo, 0.706)
    assert abs(qpar - 1) < 1e-10 and abs(qper - 1) < 1e-10


@pytest.mark.parametrize("kwargs", [dict(windowed_cov=False), dict(coords="neither")])
def test_fiducial_coords_refuse_paths_they_do_not_cover(kwargs):
    theta, hrdrag = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    call = {"coords": "fiducial", **kwargs}
    with pytest.raises(ValueError, match="coords"):
        core.build_bao_likelihood(1e6, theta, hrdrag, tracer_bin="LRG2", **call)


def _bao_theory(model, **kw):
    from desilike.theories.galaxy_clustering import (
        BAOPowerSpectrumTemplate, DampedBAOWigglesTracerPowerSpectrumMultipoles)
    theta, _ = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    template = BAOPowerSpectrumTemplate(z=0.7, fiducial=core.get_cosmo(("DESI", dict(theta))),
                                        apmode="qparqper", with_now="wallish2018")
    return DampedBAOWigglesTracerPowerSpectrumMultipoles(
        template=template, k=K, ells=(0, 2, 4), mode="recsym", smoothing_radius=15.0,
        model=model, broadband="pcs", **kw)


_AT = dict(qpar=1.06, qper=0.97, b1=2.0, dbeta=1.1, sigmas=2.0, sigmapar=6.0, sigmaper=3.0)


def test_fixed_smooth_at_unit_dilation_is_fog_damping():
    fs = _bao_theory("fog-damping",
                     pt=core.FixedSmoothBAOWigglesPowerSpectrumMultipoles(smooth_q=(1.0, 1.0)))
    ref = _bao_theory("fog-damping")
    fs(**_AT), ref(**_AT)
    np.testing.assert_array_equal(np.asarray(fs.power), np.asarray(ref.power))


def test_fixed_smooth_at_q_prime_has_move_all_mean():
    q = (_AT["qpar"], _AT["qper"])
    fs = _bao_theory("fog-damping",
                     pt=core.FixedSmoothBAOWigglesPowerSpectrumMultipoles(smooth_q=q))
    ref = _bao_theory("fog-damping move-all")
    fs(**_AT), ref(**_AT)
    np.testing.assert_allclose(np.asarray(fs.power), np.asarray(ref.power), rtol=1e-12, atol=1e-9)


def test_fixed_smooth_q_moves_only_the_wiggles():
    """Away from smooth_q the smooth part must stay put: with no wiggles in the
    template, changing q changes nothing."""
    from desilike.theories.galaxy_clustering import (
        BAOPowerSpectrumTemplate, DampedBAOWigglesTracerPowerSpectrumMultipoles)
    theta, _ = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    template = BAOPowerSpectrumTemplate(z=0.7, fiducial=core.get_cosmo(("DESI", dict(theta))),
                                        apmode="qparqper", with_now="wallish2018", only_now=True)
    th = DampedBAOWigglesTracerPowerSpectrumMultipoles(
        template=template, k=K, ells=(0, 2, 4), mode="recsym", smoothing_radius=15.0,
        model="fog-damping", broadband="pcs",
        pt=core.FixedSmoothBAOWigglesPowerSpectrumMultipoles(smooth_q=(1.06, 0.97)))
    th(**_AT)
    a = np.asarray(th.power).copy()
    th(**{**_AT, "qpar": 0.95, "qper": 1.04})
    np.testing.assert_array_equal(np.asarray(th.power), a)


# Production-like reach: the window's input grid ends near k = 0.5, so desilike
# tabulates the template only to k = 1 and P(k / q) leaves the table for q < 0.5.
K_WIDE = np.arange(0.0125, 0.5, 0.005)


def _reach_theory(template_cls, q, **template_kw):
    from desilike.theories.galaxy_clustering import DampedBAOWigglesTracerPowerSpectrumMultipoles
    theta, _ = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    template = template_cls(z=0.7, fiducial=core.get_cosmo(("DESI", dict(theta))),
                            apmode="qparqper", with_now="wallish2018", **template_kw)
    th = DampedBAOWigglesTracerPowerSpectrumMultipoles(
        template=template, k=K_WIDE, ells=(0, 2), mode="recsym", smoothing_radius=15.0,
        model="fog-damping", broadband="pcs",
        pt=core.FixedSmoothBAOWigglesPowerSpectrumMultipoles(smooth_q=q))
    th(**{**_AT, "qpar": q[0], "qper": q[1]})
    return np.asarray(th.power)


def test_template_reach_keeps_small_dilations_finite():
    """At q' < 0.5 desilike's own grid is read past its end (NaN); the extended
    template covers it."""
    from desilike.theories.galaxy_clustering import BAOPowerSpectrumTemplate
    q = (0.45, 0.62)
    assert not np.all(np.isfinite(_reach_theory(BAOPowerSpectrumTemplate, q)))
    assert np.all(np.isfinite(_reach_theory(core.ReachBAOPowerSpectrumTemplate, q, min_q=min(q))))


def test_template_reach_leaves_ordinary_dilations_unchanged():
    """The extension only appends nodes and the spline is local, so a theory that
    stays inside the old grid gives identical output."""
    from desilike.theories.galaxy_clustering import BAOPowerSpectrumTemplate
    q = (_AT["qpar"], _AT["qper"])
    np.testing.assert_array_equal(
        _reach_theory(core.ReachBAOPowerSpectrumTemplate, q, min_q=0.3),
        _reach_theory(BAOPowerSpectrumTemplate, q))
