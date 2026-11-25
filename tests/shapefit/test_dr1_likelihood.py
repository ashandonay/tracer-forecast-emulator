"""`shapefit.dr1_likelihood`: DESI DR1's compressed ShapeFit likelihood with
the mean labels' theory, which bedcosmo's tempered DR1 ShapeFit prior samples."""
import numpy as np
import pytest

from tracer_forecast_emulator.shapefit import desi_reference
from tracer_forecast_emulator.shapefit import dr1_likelihood as lik


def test_data_is_the_six_appendix_a_fits_block_diagonal():
    d = lik.data()
    assert d["mean"].shape == (24,) and d["cov"].shape == (24, 24)
    for i, t in enumerate(lik.TRACERS):
        z, vec, C = desi_reference.datavector(t)
        assert d["z"][i] == z
        np.testing.assert_array_equal(d["mean"][4 * i:4 * i + 4], vec)
        np.testing.assert_array_equal(d["cov"][4 * i:4 * i + 4, 4 * i:4 * i + 4], C)
    off = d["cov"].copy()
    for i in range(len(lik.TRACERS)):
        off[4 * i:4 * i + 4, 4 * i:4 * i + 4] = 0.0
    assert not off.any()


@pytest.mark.slow
def test_shared_cosmology_equals_one_pipeline_per_tracer():
    """One CLASS run serves all six extractors and gives exactly what each
    extractor's own pipeline gives, in LCDM and in w0wa."""
    for sample in (desi_reference.dr1_bestfit_cosmology(),
                   {**desi_reference.dr1_bestfit_cosmology(), "w0": -0.7, "wa": -1.0}):
        np.testing.assert_array_equal(lik.theory(sample, shared_cosmo=True),
                                      lik.theory(sample, shared_cosmo=False))


@pytest.mark.slow
def test_chi2_at_desis_map_is_near_desis_own():
    """At DESI's published ShapeFit-alone MAP the chi2 is DESI's own (15.22
    over 24 numbers) plus what our forward model differs by: 15.57 when
    written. A convention error (r_d, z_eff, the f sigma_s8 coefficient, m's
    sign) costs tens to thousands."""
    chi2 = -2.0 * lik.log_likelihood(desi_reference.dr1_bestfit_cosmology())
    assert desi_reference.DR1_BESTFIT_CHI2_TOTAL - 0.5 < chi2 < desi_reference.DR1_BESTFIT_CHI2_TOTAL + 1.5
