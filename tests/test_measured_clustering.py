"""The galaxy bias reproduces the measured clustering height at every cosmology,
and does not depend on how many tracers are observed."""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

pytest.importorskip("desilike",
                    reason="needs the emulator env (~/miniconda3/envs/emulator/bin/python)")

from tracer_forecast_emulator import clustering  # noqa: E402
from tracer_forecast_emulator.bao import core  # noqa: E402
from tracer_forecast_emulator.util import (  # noqa: E402
    TRACER_CONFIGS, available_ntracers, ntracers)

BINS = [t for t in TRACER_CONFIGS if t != "Lya_QSO"]
SAMPLES = [{"Om": 0.1}, {"Om": 0.8}, {"Om": 0.3, "Ok": 0.2, "w0": -0.8, "wa": -0.6},
           {"Om": 0.2, "w0": 0.0, "wa": -0.05}]


def _cosmo(sample):
    theta, _ = core._to_bao_cosmo_params(
        {**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY, **sample})
    return core.get_cosmo(("DESI", dict(theta)))


@pytest.mark.parametrize("tracer", BINS)
def test_the_fiducial_bias_is_the_measured_one(tracer):
    b1, z_ref = clustering.reference_bias(tracer)
    assert clustering.galaxy_bias(
        tracer, core._fiducial_cosmo(), z_ref) == pytest.approx(b1, rel=1e-10)


@pytest.mark.parametrize("sample", SAMPLES)
@pytest.mark.parametrize("tracer", ["LRG2", "QSO"])
def test_the_galaxy_power_keeps_its_height(tracer, sample):
    """Checked against the pipeline's own AP remap of the Kaiser multipoles."""
    cosmo = _cosmo(sample)
    _, z = clustering.reference_bias(tracer)
    k = np.geomspace(1e-3, 3.0, 4000)

    def kaiser_p0(c, b):
        f = clustering.growth_rate(c.get_fourier(), z)
        p = core._linear_pk_1d(c.get_fourier(), z)(k)
        poles = np.array([(b * b + 2 * b * f / 3 + f * f / 5) * p,
                          (4 * b * f / 3 + 4 * f * f / 7) * p, 8 * f * f / 35 * p])
        q = core.fiducial_frame_dilation(c, z)
        return np.interp(clustering.K_BAND, k, core.ap_remap_poles(k, poles, *q)[0])

    b = clustering.galaxy_bias(tracer, cosmo, z)
    fid = core._fiducial_cosmo()
    ratio = kaiser_p0(cosmo, b) / kaiser_p0(fid, clustering.reference_bias(tracer)[0])
    assert ratio.mean() == pytest.approx(1.0, abs=2e-3)


def test_an_unreachable_height_raises():
    ones = np.ones((3, 4))
    with pytest.raises(ValueError, match="no positive galaxy bias"):
        clustering.solve_bias(ones, 2.0, 3.0 * np.ones(4))


def test_a_bin_without_a_measurement_raises():
    with pytest.raises(KeyError, match="make_clustering_amplitude"):
        clustering.reference_bias("Lya_QSO")


@pytest.mark.parametrize("tracer", BINS)
def test_the_targets_outnumber_the_observed(tracer):
    assert 1.0 < available_ntracers(tracer) / ntracers(tracer) < 3.0


@pytest.mark.slow
@pytest.mark.parametrize("analysis", ["bao", "shapefit"])
def test_bias_and_fog_do_not_depend_on_N(analysis, monkeypatch):
    theta, hrdrag = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    z = core.get_tracer_config("LRG2", data_release="dr1")["z_eff"]
    densities = []
    hod = core._hod_halo_props
    monkeypatch.setattr(core, "_hod_halo_props", lambda nbar_comoving, **kw: (
        densities.append(nbar_comoving) or hod(nbar_comoving=nbar_comoving, **kw)))
    params = []
    for factor in (0.1, 1.0):
        n = factor * ntracers("LRG2")
        if analysis == "bao":
            info = core.build_bao_likelihood(n, theta, hrdrag, "LRG2", z_eff=z)
        else:
            from tracer_forecast_emulator.shapefit import core as sf
            info = sf.build_shapefit_likelihood(
                n, sf._to_shapefit_cosmo_params(dict(sf.FIDUCIAL_SAMPLE)), "LRG2", z_eff=z)
        params.append(info["params"])
    key = "b1" if analysis == "bao" else "b1p"
    assert params[0][key] == params[1][key]
    assert len(set(densities)) == 1


@pytest.mark.parametrize("sample", SAMPLES)
def test_the_forest_keeps_its_height(sample):
    """b_F and b_Q at a sampled cosmology give the fiducial band power."""
    from tracer_forecast_emulator.bao import lya
    fid = lya.LyaForecast()
    fc = lya.LyaForecast(cosmo=_cosmo(sample))
    for i in (2, len(fc.z) // 2):
        z = fc.z[i]
        m, m0 = (clustering.monopole_moments(c, z) for c in (fc.cosmo, fid.cosmo))
        for b, b0, beta, beta0 in ((fc.b_F, fid.b_F, fc.beta_F, fid.beta_F),
                                   (fc.b_Q, fid.b_Q, fc.beta_Q, fid.beta_Q)):
            p, p0 = (x[i] ** 2 * (np.array([1, 2 * y[i], y[i] ** 2]) @ q)
                     for x, y, q in ((b, beta, m), (b0, beta0, m0)))
            assert np.mean(p / p0) == pytest.approx(1.0, abs=1e-10)
    np.testing.assert_array_equal(fc.beta_F, fid.beta_F)
