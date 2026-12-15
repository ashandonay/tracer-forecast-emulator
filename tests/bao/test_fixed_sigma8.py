"""Every sampled BAO cosmology has the fiducial sigma8, with A_s derived.

With A_s fixed, sigma8 follows the growth of each cosmology. Near w0 + wa = 0 it
collapses, the HOD's mass cut runs into the bottom of the halo-mass grid, and b1
(so sigma) means nothing.
"""
import math

import pytest

from tracer_forecast_emulator.bao import core

# The last two are where a fixed A_s leaves sigma8 too small to host LRG2.
SAMPLES = [
    {"Om": 0.15},
    {"Om": 0.9},
    {"Om": 0.30, "Ok": 0.2, "w0": -0.8, "wa": -0.6},
    {"Om": 0.08},
    {"Om": 0.20, "w0": 0.0, "wa": -0.05},
]


def _cosmo(sample):
    theta, _ = core._to_bao_cosmo_params(
        {**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY, **sample})
    return core.get_cosmo(("DESI", dict(theta)))


def _ln10As(cosmo):
    return math.log(1e10 * float(cosmo.get_primordial().A_s))


def test_the_fiducial_amplitude_is_DESIs():
    from cosmoprimo.fiducial import DESI
    core.assert_desi_fiducial()
    assert core._sigma8_fid() == pytest.approx(
        float(DESI().get_fourier().sigma8_m), rel=1e-4)


def test_the_guard_refuses_another_amplitude(monkeypatch):
    monkeypatch.setattr(core, "_LN10A_S_FID", 3.044)
    with pytest.raises(ValueError, match="ln10A_s"):
        core.assert_desi_fiducial()


def test_the_fiducial_keeps_its_A_s():
    assert _ln10As(_cosmo({})) == pytest.approx(core._LN10A_S_FID, abs=1e-10)


@pytest.mark.parametrize("sample", SAMPLES)
def test_sampled_cosmologies_have_the_fiducial_sigma8(sample):
    cosmo = _cosmo(sample)
    assert float(cosmo.sigma8_m) == pytest.approx(core._sigma8_fid(), rel=1e-10)
    assert abs(_ln10As(cosmo) - core._LN10A_S_FID) > 0.1


@pytest.mark.parametrize("sample", SAMPLES)
def test_the_halo_model_hosts_the_sample(sample):
    cosmo = _cosmo(sample)
    b1, logMcut = core._hod_halo_props(
        4e-4, 0.7, cosmo, cosmo.get_fourier(), "LRG")[:2]
    assert logMcut > core._LOG_M_GRID_AM[0] + 1.0
    assert 1.0 < b1 < 5.0
