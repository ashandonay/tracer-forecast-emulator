"""The covariance's shot noise is the one DESI's power spectrum estimator has."""
from types import SimpleNamespace

import numpy as np
import pytest

from tracer_forecast_emulator.bao import windowed_cov as wc
from tracer_forecast_emulator.shapefit.benchmark_desi import P_SHOT_PUB
from tracer_forecast_emulator.util import ntracers, ntracers_range

BAO_BINS = ("BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO")


@pytest.mark.parametrize("tracer", sorted(P_SHOT_PUB))
def test_matches_desi_published_shot_noise(tracer):
    assert wc.desi_shot_noise(tracer) == pytest.approx(P_SHOT_PUB[tracer], rel=2e-3)


@pytest.mark.parametrize("tracer", BAO_BINS + ("LRG3",))
def test_table_covers_the_training_box(tracer):
    lo, hi = ntracers_range(tracer, "dr1")
    n = ntracers(tracer, "dr1")
    values = [wc.desi_shot_noise(tracer, x / n) for x in np.geomspace(lo, hi, 7)]
    assert np.all(np.isfinite(values)) and min(values) > 0


def test_outside_the_table_raises():
    with pytest.raises(ValueError, match="tabulated"):
        wc.desi_shot_noise("LRG2", 1e-4)


@pytest.mark.parametrize("n_factor", [0.05, 1.0, 2.5])
@pytest.mark.parametrize("built_at_n", [False, True])
def test_renorm_puts_thecov_on_desi_shot_noise(n_factor, built_at_n):
    """s I12/I22 of the kernels, at the design density, is DESI's shot noise / n_factor."""
    from tracer_forecast_emulator.bao.fkp_analytic_cov import fkp_p0_for
    rng = np.random.default_rng(1)
    nx, w = rng.uniform(1e-4, 6e-4, 20000), rng.uniform(1.0, 3.0, 20000)
    gnf = n_factor if built_at_n else 1.0
    g = SimpleNamespace(_randoms={"NZ": nx * gnf, "WEIGHT": w}, alpha=0.08)
    s = wc._desi_shot_renorm(g, "LRG2", n_factor, geom_n_factor=gnf)

    def i12_over_i22(f):
        t = w / (1.0 + nx * f * fkp_p0_for("LRG2")) ** 2
        return t.sum() / (nx * f * t).sum()

    r = wc._shotnoise_ratio(g, "LRG2", n_factor, n_ref=gnf, geom_n_factor=gnf)
    assert s * r * i12_over_i22(gnf) == pytest.approx(
        wc.desi_shot_noise("LRG2", n_factor) / n_factor, rel=1e-5)
