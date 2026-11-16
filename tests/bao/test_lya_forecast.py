"""bao/lya.py: the Lya auto + cross BAO Fisher forecast and its vendored DR1 inputs.

The fast tests check the vendored tables against the catalog counts they were
built from. The slow ones build the forecast at DESI's fiducial and check its
structure: n_eff is linear in the quasar count, sigma(N) runs from the
noise-dominated 1/N limit toward the sample-variance plateau, auto + cross beats
either alone, and the answer is converged in kmax. None of them compares to
DESI's measured Lya BAO error, which is a diagnostic and never a target.

`test_ratio_tracks_the_noise_power_law` guards the result bedcosmo relies on:
sigma(N)/sigma(N_nominal) from this model follows bedcosmo's analytic noise-power
law at x = 0.22 (LYA_NOISE_POWER_X) over the design range. If an input change
moves it, bedcosmo's law no longer describes this forecast.
"""
import numpy as np
import pytest

from tracer_forecast_emulator.bao import lya


def test_noise_table_reproduces_the_dr1_forest_count():
    inp = lya.LyaInputs.load()
    d = np.load(lya._DATA / "lya" / "Lya_QSO_forest_noise.npz")
    # DESI 2024 IV Table 1: 428,403 valid region-A forests.
    assert int(d["n_forests"]) == 428_403
    assert int(d["n_nonpositive_noise_pixels"]) == 0
    assert inp.area_deg2 == 9500.0
    assert inp.coverage_hist.shape == (len(inp.z_edges) - 1, len(inp.logpn_edges) - 1)
    dB = np.load(lya._DATA / "lya" / "Lya_QSO_forest_noise_regionB.npz")
    # DESI 2024 IV Table 1: 137,432 valid region-B forests.
    assert int(dB["n_forests"]) == 137_432
    assert int(dB["n_nonpositive_noise_pixels"]) == 0
    assert inp.coverage_hist_B.shape == inp.coverage_hist.shape
    with open(lya._DATA / "lya" / "dr1_lya_qso_tracer_counts.csv") as f:
        header = f.readline()
    # DESI 2024 IV Table 1: 709,565 Lya x QSO tracers at z > 1.77.
    assert "709565 tracers" in header
    assert inp.qso_counts.sum() <= 709_565 and inp.qso_counts.sum() > 709_000


def test_p1d_and_flux_params_are_well_formed():
    inp = lya.LyaInputs.load()
    assert np.all(inp.p1d > 0) and np.all(np.diff(inp.p1d_k) > 0)
    assert np.all(np.diff(inp.p1d_z) > 0) and np.all(np.diff(inp.beta_z) > 0)
    assert np.all(inp.beta > 0)


@pytest.fixture(scope="module")
def forecast():
    return lya.LyaForecast()


@pytest.mark.slow
def test_n_eff_is_linear_in_the_quasar_count(forecast):
    np.testing.assert_allclose(forecast.n_eff(0.5), 0.5 * forecast.n_eff(1.0), rtol=1e-12)


@pytest.mark.slow
def test_sigma_runs_from_the_noise_limit_to_the_plateau(forecast):
    def slope(r, eps=1e-2):
        lo, hi = forecast.sigmas(r * (1 - eps)), forecast.sigmas(r * (1 + eps))
        g = lambda s: np.sqrt(s["sigma_alpha_par"] * s["sigma_alpha_perp"])
        return (np.log(g(hi)) - np.log(g(lo))) / (np.log(1 + eps) - np.log(1 - eps))

    assert slope(0.01) == pytest.approx(-1.0, abs=0.1)
    assert -0.5 < slope(50.0) < 0.0


@pytest.mark.slow
def test_auto_plus_cross_beats_either_alone(forecast):
    both = forecast.sigmas()
    for kw in (dict(include_cross=False), dict(include_auto=False)):
        one = lya.LyaForecast(**kw).sigmas()
        assert one["sigma_alpha_par"] > both["sigma_alpha_par"]
        assert one["sigma_alpha_perp"] > both["sigma_alpha_perp"]


@pytest.mark.slow
def test_region_b_adds_information(forecast):
    a_only = lya.LyaForecast(include_region_b=False).sigmas()
    both = forecast.sigmas()
    assert both["sigma_alpha_par"] < a_only["sigma_alpha_par"]
    assert both["sigma_alpha_perp"] < a_only["sigma_alpha_perp"]


@pytest.mark.slow
def test_converged_in_kmax(forecast):
    lo = lya.LyaForecast(kmax=0.3, nk=180).sigmas()
    hi = forecast.sigmas()
    for key in ("sigma_alpha_par", "sigma_alpha_perp"):
        assert lo[key] == pytest.approx(hi[key], rel=0.02)


@pytest.mark.slow
@pytest.mark.parametrize("r", [0.25, 0.5, 1.144, 2.0])
def test_ratio_tracks_the_noise_power_law(forecast, r):
    x = 0.22
    g = lambda s: np.sqrt(s["sigma_alpha_par"] * s["sigma_alpha_perp"])
    ratio = g(forecast.sigmas(r)) / g(forecast.sigmas(1.0))
    assert ratio == pytest.approx((1 + 1 / (r * x)) / (1 + 1 / x), rel=0.03)


@pytest.mark.slow
def test_ratio_table_is_self_describing_and_reproduces_the_forecast(forecast, tmp_path):
    path = tmp_path / "Lya_QSO.npz"
    lya.write_ratio_table(path, forecast, n_ratio=np.array([0.5, 1.0, 2.0]), provenance="test")
    t = np.load(path)
    assert str(t["kind"]) == "table" and str(t["output"]) == "ratio_to_nominal"
    assert list(t["param_names"]) == ["N_tracers"]
    assert list(t["target_names"]) == list(lya.RATIO_TARGETS)
    assert float(t["n_nominal"]) == 709_565
    np.testing.assert_allclose(t["values"][1], [1.0, 1.0, 0.0], atol=1e-15)
    nom, half = forecast.sigmas(1.0), forecast.sigmas(0.5)
    np.testing.assert_allclose(
        t["values"][0],
        [half["sigma_alpha_par"] / nom["sigma_alpha_par"],
         half["sigma_alpha_perp"] / nom["sigma_alpha_perp"], half["rho"] - nom["rho"]], rtol=1e-12)
    with pytest.raises(ValueError, match="contain 1"):
        lya.ratio_table(forecast, np.array([0.5, 2.0]))
