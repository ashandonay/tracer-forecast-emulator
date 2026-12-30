"""bao/lya.py: the Lya auto + cross BAO Fisher forecast and its vendored DR1 inputs.

The fast tests check the vendored tables against the catalog counts they were
built from. The slow ones build the forecast at DESI's fiducial and check its
structure: n_eff is linear in the quasar count, sigma(N) runs from the
noise-dominated 1/N limit toward the sample-variance plateau, auto + cross beats
either alone, and the answer is converged in kmax. None of them compares to
DESI's measured Lya BAO error, which is a diagnostic and never a target.
"""
import numpy as np
import pytest

from tracer_forecast_emulator.bao import lya


def test_noise_table_reproduces_the_dr1_forest_count():
    inp = lya.LyaInputs.load()
    d = np.load(lya.lya_table_path("Lya_QSO_forest_noise.npz"))
    # DESI 2024 IV Table 1: 428,403 valid region-A forests.
    assert int(d["n_forests"]) == 428_403
    # The noise is 1/w - 7.5 var_lss (picca's var_lss_mod): only the brightest
    # pixels, whose pipeline noise is negligible, come out non-positive.
    assert float(d["var_lss_mod"]) == 7.5 and inp.var_lss_mod == 7.5
    assert 0 < int(d["n_nonpositive_noise_pixels"]) < 0.005 * int(d["n_valid_pixels"])
    assert inp.area_deg2 == 9500.0
    assert inp.coverage_hist.shape == (len(inp.z_edges) - 1, len(inp.logpn_edges) - 1)
    dB = np.load(lya.lya_table_path("Lya_QSO_forest_noise_regionB.npz"))
    # DESI 2024 IV Table 1: 137,432 valid region-B forests.
    assert int(dB["n_forests"]) == 137_432
    assert float(dB["var_lss_mod"]) == 7.5
    assert 0 < int(dB["n_nonpositive_noise_pixels"]) < 0.005 * int(dB["n_valid_pixels"])
    assert inp.coverage_hist_B.shape == inp.coverage_hist.shape
    with open(lya.lya_table_path("dr1_lya_qso_tracer_counts.csv")) as f:
        header = f.readline()
    # DESI 2024 IV Table 1: 709,565 Lya x QSO tracers at z > 1.77.
    assert "709565 tracers" in header
    assert inp.qso_counts.sum() <= 709_565 and inp.qso_counts.sum() > 709_000


def test_nominal_counts_are_the_design_budgets():
    """N / N_nominal must mean the same in the forecast and in the N_tracers box."""
    from tracer_forecast_emulator import util
    assert util.ntracers("Lya_QSO", "dr1") == lya.N_QSO_TRACERS["dr1"]
    if (util.PACKAGE_DATA_DIR / "dr2" / "desi_tracers.csv").exists():
        assert util.ntracers("Lya_QSO", "dr2") == lya.N_QSO_TRACERS["dr2"]


def test_a_release_without_tables_raises(tmp_path, monkeypatch):
    from tracer_forecast_emulator import util
    monkeypatch.setattr(util, "PACKAGE_DATA_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="dr2"):
        lya.LyaInputs.load("dr2")


@pytest.mark.slow
def test_a_release_brings_its_survey_and_keeps_dr1s_tracers(forecast, tmp_path, monkeypatch):
    """Another release's tables change the survey alone. A made-up one with DR1's
    densities on twice the sky has DR1's Fisher matrix twice over, at its own count."""
    import shutil
    from tracer_forecast_emulator import util
    from tracer_forecast_emulator.bao import core
    src = lya.lya_table_path("Lya_QSO_forest_noise.npz").parent
    shutil.copytree(src, tmp_path / "dr1" / "lya")
    d = tmp_path / "dr2" / "lya"
    d.mkdir(parents=True)
    for name in ("Lya_QSO_forest_noise.npz", "Lya_QSO_forest_noise_regionB.npz"):
        t = dict(np.load(src / name))
        t["coverage_hist"], t["area_deg2"] = 2 * t["coverage_hist"], 2 * t["area_deg2"]
        np.savez(d / name, **t)
    q = np.loadtxt(src / "dr1_lya_qso_tracer_counts.csv", delimiter=",")
    np.savetxt(d / "dr2_lya_qso_tracer_counts.csv", q * [1, 1, 2], delimiter=",")
    monkeypatch.setattr(util, "PACKAGE_DATA_DIR", tmp_path)
    two = lya.LyaForecast(data_release="dr2")
    np.testing.assert_allclose(two.fisher()["F"], 2 * forecast.fisher()["F"], rtol=1e-12)
    np.testing.assert_array_equal(two.b_F, forecast.b_F)
    defaults = dict(core.PARAM_DEFAULTS)
    _, vals, err, _ = lya._worker_lya_sigma(
        ({"N_tracers": float(lya.N_QSO_TRACERS["dr2"]), "Om": 0.3, "hrdrag": 100.0}, defaults, "dr2"))
    _, ref, _, _ = lya._worker_lya_sigma(
        ({"N_tracers": float(lya.N_QSO_TRACERS["dr1"]), "Om": 0.3, "hrdrag": 100.0}, defaults, "dr1"))
    assert err is None
    np.testing.assert_allclose(vals[:2], np.array(ref[:2]) / np.sqrt(2), rtol=1e-10)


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
def test_absolute_table_is_self_describing_and_reproduces_the_forecast(forecast, tmp_path):
    path = tmp_path / "Lya_QSO.npz"
    lya.write_table(path, forecast, n_ratio=np.array([0.5, 1.0, 2.0]), provenance="test")
    t = np.load(path)
    assert str(t["kind"]) == "table" and str(t["output"]) == "absolute"
    assert list(t["target_names"]) == list(lya.ABSOLUTE_TARGETS)
    assert float(t["n_nominal"]) == 709_565 and float(t["z_eff"]) == lya.Z_EFF
    assert str(t["data_release"]) == "dr1"
    assert 98.0 < float(t["hrdrag"]) < 100.5                   # DESI fiducial h r_d [Mpc/h]
    half = forecast.sigmas(0.5)
    np.testing.assert_allclose(
        t["values"][0],
        [half["sigma_alpha_par"] * float(t["DH_over_rd"]),
         half["sigma_alpha_perp"] * float(t["DM_over_rd"]), half["rho"]], rtol=1e-12)


@pytest.mark.slow
def test_ratio_table_is_self_describing_and_reproduces_the_forecast(forecast, tmp_path):
    path = tmp_path / "Lya_QSO.npz"
    lya.write_table(path, forecast, n_ratio=np.array([0.5, 1.0, 2.0]), provenance="test",
                    output="ratio_to_nominal")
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


@pytest.mark.slow
def test_resurvey_reproduces_the_forecast_and_patches_add(forecast):
    inp = forecast.inp
    same = forecast.resurvey(inp.coverage_hist, inp.coverage_hist_B, inp.area_deg2, inp.qso_counts)
    np.testing.assert_array_equal(same.fisher(0.7)["F"], forecast.fisher(0.7)["F"])
    # Two patches at the full survey's density: their Fisher matrices add to the whole.
    f = 0.3
    a = forecast.resurvey(f * inp.coverage_hist, f * inp.coverage_hist_B, f * inp.area_deg2,
                          f * inp.qso_counts)
    b = forecast.resurvey((1 - f) * inp.coverage_hist, (1 - f) * inp.coverage_hist_B,
                          (1 - f) * inp.area_deg2, (1 - f) * inp.qso_counts)
    np.testing.assert_allclose(a.fisher()["F"] + b.fisher()["F"], forecast.fisher()["F"], rtol=1e-12)


@pytest.mark.slow
def test_kpar_cut_only_removes_information(forecast):
    cut = lya.LyaForecast(kpar_min=0.02).sigmas()
    full = forecast.sigmas()
    assert cut["sigma_alpha_par"] > full["sigma_alpha_par"]
    assert cut["sigma_alpha_perp"] > full["sigma_alpha_perp"]


@pytest.mark.slow
def test_nuisance_fisher_extends_the_bao_fisher(forecast):
    """Its alpha block is the BAO-only Fisher; marginalizing can only lose information."""
    out = forecast.nuisance_fisher()
    np.testing.assert_allclose(out["F"][:2, :2], forecast.fisher()["F"], rtol=1e-10)
    assert out["params"] == lya.nuisance_params(True, True)[0]
    s = forecast.marginalized_sigmas()
    assert s["sigma_alpha_par_marg"] >= s["sigma_alpha_par_fixed"]
    assert s["sigma_alpha_perp_marg"] >= s["sigma_alpha_perp_fixed"]


@pytest.mark.slow
def test_metal_offsets_make_the_cross_complex(forecast):
    """A misplaced metal or a quasar shift has an odd-in-mu (imaginary) cross part,
    so the cross-only Fisher gains information on it that the real part lacks."""
    cross = lya.LyaForecast(include_auto=False, include_cross=True, nk=60, nmu=16)
    F = cross.nuisance_fisher(params=["dr_par"], priors={})["F"]
    assert F[2, 2] > 0                      # dr_par is constrained only by the imaginary part
    np.testing.assert_allclose(F[:2, 2], 0.0, atol=1e-12 * F[2, 2])


@pytest.mark.slow
def test_p1d_is_read_at_k_v_equals_k_par_times_dr_dv(forecast):
    """k_v [s/km] = k_par [h/Mpc] * dr/dv, inside the measured range at BAO scales;
    dividing instead put every mode past the table's end, where P_1D is ~15x smaller."""
    i = int(np.argmin(np.abs(forecast.z - lya.Z_EFF)))
    kpar = np.array([0.05, 0.1, 0.3])
    kv = kpar * forecast.drdv[i]
    inp = forecast.inp
    assert np.all((kv > inp.p1d_k[0]) & (kv < inp.p1d_k[-1]))
    got = forecast._p1d_mpc(i, kpar) / forecast.drdv[i]            # km/s
    lo = int(np.searchsorted(inp.p1d_z, forecast.z[i]) - 1)
    bracket = [np.interp(kv, inp.p1d_k, inp.p1d[j]) for j in (lo, lo + 1)]
    assert np.all(got <= np.maximum(*bracket) * 1.01) and np.all(got >= np.minimum(*bracket) * 0.99)
    assert np.all(np.diff(got) < 0)                                  # P_1D falls with k


@pytest.mark.slow
def test_desi_weights_cannot_beat_optimal(forecast):
    """Any weighting's n_eff is at most the optimal one (Cauchy-Schwarz); DESI's
    var_lss_mod weights come close to it."""
    desi = lya.LyaForecast(weighting="desi", nk=60, nmu=16)
    opt = lya.LyaForecast(nk=60, nmu=16)
    ne_d, ne_o = desi.n_eff(1.0), opt.n_eff(1.0)
    ok = ne_o > 0
    assert np.all(ne_d[ok] <= ne_o[ok] * (1 + 1e-12))
    assert np.median(ne_d[ok] / ne_o[ok]) > 0.9



def test_continuum_transfer_limits():
    k = np.geomspace(1e-5, 10.0, 400)
    t = lya.continuum_transfer(k, 400.0)
    assert np.all((t >= 0) & (t <= 1))
    q = 0.5 * k[:5] * 400.0
    np.testing.assert_allclose(t[:5], q ** 4 / 45.0, rtol=1e-3)     # mean and slope both gone
    assert t[-1] > 0.999                                            # short modes untouched
    # Continuous across the small-q switch: both sides match the q^4/45 series.
    qq = np.array([0.0499, 0.0501])
    np.testing.assert_allclose(lya.continuum_transfer(qq * 2 / 400.0, 400.0), qq ** 4 / 45.0, rtol=1e-3)


@pytest.mark.slow
def test_continuum_projection_only_removes_information(forecast):
    off = lya.LyaForecast(continuum=False).sigmas()
    on = forecast.sigmas()
    assert on["sigma_alpha_par"] > off["sigma_alpha_par"]
    assert on["sigma_alpha_perp"] > off["sigma_alpha_perp"]


def test_exact_projection_transfer_is_tabulated_and_near_the_analytic_one():
    """The noise tables carry picca's exact weighted projection transfer; the
    analytic mean-and-slope T for a contiguous unweighted forest bounds it from above
    to within a few percent at BAO scales."""
    inp = lya.LyaInputs.load()
    for t in (inp.transfer, inp.transfer_B):
        assert t is not None and t.shape == (len(inp.z_edges) - 1, len(inp.transfer_k))
        assert np.all((t >= 0) & (t <= 1))
    k = inp.transfer_k
    z = 0.5 * (inp.z_edges[1:] + inp.z_edges[:-1])
    i = int(np.argmin(np.abs(z - 2.33)))
    bao = (k > 0.04) & (k < 0.2)
    assert np.all(inp.transfer[i, bao] > 0.9)
    assert np.all(inp.transfer[i, k < 0.005] < 0.05)                  # mean and slope gone


@pytest.mark.slow
def test_fiducial_and_theta_coordinates_agree_away_from_the_fiducial():
    """Every input is an observed quantity, so the coordinates are a change of
    variables: the forecast in DESI's fiducial frame and in theta's own agree."""
    from tracer_forecast_emulator.bao import core
    th, _ = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, "Om": 0.40, "hrdrag": 99.08})
    c = core.get_cosmo(("DESI", dict(th)))
    fid = lya.LyaForecast(cosmo=c, coords="fiducial", nk=80, nmu=24).sigmas()
    tht = lya.LyaForecast(cosmo=c, coords="theta", nk=80, nmu=24).sigmas()
    for key in ("sigma_alpha_par", "sigma_alpha_perp", "rho"):
        assert fid[key] == pytest.approx(tht[key], rel=1e-3)


@pytest.mark.slow
def test_label_worker_scales_exactly_with_hrdrag():
    from tracer_forecast_emulator.bao import core
    base = {"N_tracers": 709_565.0, "Om": 0.30}
    _, a, err_a, _ = lya._worker_lya_sigma(({**base, "hrdrag": 100.0}, dict(core.PARAM_DEFAULTS), "dr1"))
    _, b, err_b, _ = lya._worker_lya_sigma(({**base, "hrdrag": 150.0}, dict(core.PARAM_DEFAULTS), "dr1"))
    assert err_a is None and err_b is None
    np.testing.assert_allclose(b[:2], np.array(a[:2]) * 100 / 150, rtol=1e-10)
    assert b[2] == pytest.approx(a[2], abs=1e-12)
