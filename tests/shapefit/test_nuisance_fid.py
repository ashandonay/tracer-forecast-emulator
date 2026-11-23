"""`nuisance_fid` must reach the COVARIANCE, not only the derivatives.

The trap this guards: setting the values on `likelihood.all_params` after the
build moves the derivatives while C_gauss is already constructed, so a
"derivatives only" and a "both channels" arm come out byte-identical and the
measurement silently answers a different question than it claims.
"""

import numpy as np
import pytest


TR = "LRG2"
NF = {"alpha0p": 12.5, "sn2p": -5.0}      # ~1 sigma of their priors


@pytest.fixture(scope="module")
def builds():
    from tracer_forecast_emulator.shapefit import mcmc
    a = mcmc.build(TR, "rept", cosmo="fiducial")
    b = mcmc.build(TR, "rept", cosmo="fiducial", nuisance_fid=NF)
    return a, b


def test_covariance_actually_moves(builds):
    """The whole point: C must differ, or only the derivatives moved."""
    a, b = builds
    Ca = np.asarray(a["cov_components"]["C_total"], dtype=float)
    Cb = np.asarray(b["cov_components"]["C_total"], dtype=float)
    dev = np.max(np.abs(Cb - Ca) / np.maximum(np.abs(Ca), 1e-30))
    assert dev > 1e-6, (
        f"C_total is unchanged (max rel dev {dev:.2e}) -- nuisance_fid did not "
        "reach the covariance, which is the failure this test exists for")


def test_data_vector_also_moves(builds):
    """`params` feeds the synthetic mock too, so it must move with them."""
    a, b = builds
    da = np.asarray(a["observable"].flatdata, dtype=float)
    db = np.asarray(b["observable"].flatdata, dtype=float)
    assert np.max(np.abs(db - da) / np.abs(da)) > 1e-6


def test_none_is_a_no_op(builds):
    """The default must reproduce the build without nuisance_fid exactly."""
    from tracer_forecast_emulator.shapefit import mcmc
    a, _ = builds
    c = mcmc.build(TR, "rept", cosmo="fiducial", nuisance_fid=None)
    Ca = np.asarray(a["cov_components"]["C_total"], dtype=float)
    Cc = np.asarray(c["cov_components"]["C_total"], dtype=float)
    assert np.allclose(Ca, Cc, rtol=1e-12, atol=0.0)


def test_unknown_name_raises():
    """A typo must fail loudly, not be silently ignored."""
    from tracer_forecast_emulator.shapefit import mcmc
    with pytest.raises(ValueError, match="not in the theory"):
        mcmc.build(TR, "rept", cosmo="fiducial",
                   nuisance_fid={"alpha0p": 1.0, "not_a_param": 2.0})
