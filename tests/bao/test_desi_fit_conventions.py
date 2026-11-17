"""bao/§125: the BAO Fisher follows DESI 2024 III's fit conventions in both frames.

Pins the four conventions that differed from DESI without a physics reason:

1. Config-space broadband is DESI's `pcs2`: the b_{ell,0}, b_{ell,2} polynomial
   terms plus the Hankel-transformed a_{2,0}, a_{2,1} spline terms on the
   quadrupole. The spline columns are computed directly; they must span the same
   directions as desilike's own `pcs2` responses.
2. Sigma_perp ~ N(fid, 1.0), Sigma_par ~ N(fid, 2.0), Sigma_s ~ N(fid, 2.0)
   (Table 5) in both frames.
3. dbeta is fixed in monopole-only (qiso) fits, including the windowed Fourier
   path, where desilike's own auto-fix does not trigger.
4. Config derivatives use a 5-point stencil (converged; not pinned here).

The config MCMC uses the same broadband and priors, so its posterior curvature
reproduces the Fisher labels; its optional DESI prior centres are Table 6's
post-reconstruction values.
"""
from pathlib import Path

import numpy as np
import pytest

_BUNDLE_DIR = Path.home() / "data" / "desi" / "bao_dr1" / "likelihoods"


def _has_bundles():
    return _BUNDLE_DIR.is_dir() and any(_BUNDLE_DIR.glob("likelihood_correlation-recon-poles_*.h5"))


def test_config_prior_widths_follow_desi_table5():
    from tracer_forecast_emulator.bao import config_space as cs
    assert cs._DESI_PRIOR_SCALE == {"sigmapar": 2.0, "sigmaper": 1.0, "sigmas": 2.0}


def test_fourier_prior_widths_follow_desi_table5():
    from tracer_forecast_emulator.bao import core
    from tracer_forecast_emulator import util
    th, hr = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    info = core.build_bao_likelihood(
        N_tracers=util.ntracers("LRG2", "dr1"), theta_cosmo=th, hrdrag=hr, tracer_bin="LRG2",
        data_release="dr1", apmode="qparqper")
    params = info["likelihood"].all_params
    assert params["sigmaper"].prior.scale == pytest.approx(1.0)
    assert params["sigmapar"].prior.scale == pytest.approx(2.0)
    assert not params["dbeta"].fixed          # anisotropic fits keep dbeta free


def _lean_info(tracer):
    from tracer_forecast_emulator.bao import config_space as cs, core
    from tracer_forecast_emulator import util
    gen = cs.XiSigmaGenerator(tracer)
    n = util.ntracers(tracer, "dr1")
    th, hr = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    info = core.build_bao_likelihood(
        N_tracers=n, theta_cosmo=th, hrdrag=hr, tracer_bin=tracer, zrange=gen.cfg["zrange"],
        z_eff=float(util.effective_redshift(tracer, n)), area=util.tracer_area(tracer, "dr1"),
        apmode=gen.apmode, lean=True)
    return gen, info


@pytest.mark.skipif(not _has_bundles(), reason="DESI DR1 correlation bundles not available")
def test_spline_columns_span_desilike_pcs2():
    from desilike.theories.galaxy_clustering import (
        DampedBAOWigglesTracerCorrelationFunctionMultipoles as XiT)
    from tracer_forecast_emulator.bao import config_space as cs

    gen, info = _lean_info("LRG2")
    b = gen.bundle
    cols = cs.pcs2_spline_columns(info["template"], b)
    assert cols.shape[1] == 2

    t = XiT(s=b["th_s"][0], ells=tuple(b["th_ells"]), template=info["template"], mode="recsym",
            smoothing_radius=float(gen.cfg["smoothing_scale"]), model="fog-damping", broadband="pcs2")
    names = {p.name for p in t.all_params}
    zero = {**{k: v for k, v in info["params"].items() if k in names},
            **{p.name: 0.0 for p in t.all_params if p.name[:2] in ("al", "bl")}}

    def pred(o):
        t(**{**zero, **o})
        return b["W"] @ np.concatenate(list(np.asarray(t.corr)))

    y0 = pred({})
    ref = np.stack([pred({n: 1.0}) - y0 for n in ("al2_0", "al2_1")], axis=1)
    # desilike's column must lie in the span of ours (scale is irrelevant to a Fisher).
    coef, *_ = np.linalg.lstsq(cols, ref, rcond=None)
    resid = np.linalg.norm(ref - cols @ coef, axis=0) / np.linalg.norm(ref, axis=0)
    assert np.all(resid < 2e-3), resid


@pytest.mark.skipif(not _has_bundles(), reason="DESI DR1 correlation bundles not available")
def test_monopole_only_fit_has_no_spline_terms():
    from tracer_forecast_emulator.bao import config_space as cs
    gen, info = _lean_info("BGS")
    assert cs.pcs2_spline_columns(info["template"], gen.bundle).shape[1] == 0


@pytest.mark.slow
def test_windowed_qiso_fourier_fixes_dbeta():
    from tracer_forecast_emulator.bao import core, windowed_cov as wc
    from tracer_forecast_emulator import util
    if not util.thecov_kernel_path("QSO", 1.0, 0.01, "bao", 0.30).exists():
        pytest.skip("no BAO thecov kernel for QSO")
    th, hr = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    info = core.build_bao_likelihood(
        N_tracers=util.ntracers("QSO", "dr1"), theta_cosmo=th, hrdrag=hr, tracer_bin="QSO",
        data_release="dr1", apmode="qiso", kmax_cov=0.30,
        wmatrix=wc.bao_fit_wmatrix("QSO", kmax=0.30, apmode="qiso"), windowed_cov=True)
    assert info["likelihood"].all_params["dbeta"].fixed


def test_mcmc_canonical_centres_are_table6_post_recon():
    """DESI 2024 III Table 6 post-recon (Sigma_perp, Sigma_par), Table 5 sigma_s = 2."""
    from tracer_forecast_emulator.bao import config_space as cs
    expected_par = {"BGS": 8.0, "LRG1": 6.0, "LRG2": 6.0, "LRG3_ELG1": 6.0, "ELG2": 6.0, "QSO": 6.0}
    for tracer, par in expected_par.items():
        assert cs._DESI_CANONICAL_CENTERS[tracer] == {"sigmapar": par, "sigmaper": 3.0, "sigmas": 2.0}


@pytest.mark.slow
@pytest.mark.skipif(not _has_bundles(), reason="DESI DR1 correlation bundles not available")
def test_config_mcmc_curvature_matches_fisher():
    """At zero residual the MCMC log-posterior Hessian IS the Fisher matrix, so
    sigma_q from `make_log_prob(bb_basis='desi_pcs2')` must reproduce
    `bundle_fisher_sigmas` -- same broadband, same priors (bao/§125)."""
    from tracer_forecast_emulator.bao import config_space as cs
    info, native, bundle = cs.build_native_theory_mcmc("LRG2", "qparqper")
    _, cov = cs.gaussxi_cov_on_bundle_grid("LRG2", info, bundle)
    bundle["cov"] = cov
    model = cs._predict(native, bundle, dict(info["params"]))
    bundle["obs_data"] = list(np.split(model, np.cumsum([len(s) for s in bundle["obs_s"]])[:-1]))
    sigma_fisher = np.sqrt(np.diag(cs.bundle_fisher_sigmas("LRG2", cov_override=cov, info=info, bundle=bundle)["cov_q"]))

    log_prob, names, fid = cs.make_log_prob(info, native, bundle, "qparqper", "LRG2", bb_basis="desi_pcs2")
    steps = {"qpar": 2e-3, "qper": 2e-3, "b1": 1e-2, "dbeta": 1e-2, "sigmas": 2e-2, "sigmapar": 2e-2, "sigmaper": 2e-2}
    x0 = np.array([fid[n] for n in names]); h = np.array([steps[n] for n in names]); n = len(x0)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            ei, ej = np.eye(n)[i] * h[i], np.eye(n)[j] * h[j]
            H[i, j] = H[j, i] = (log_prob(x0 + ei + ej) - log_prob(x0 + ei - ej)
                                 - log_prob(x0 - ei + ej) + log_prob(x0 - ei - ej)) / (4 * h[i] * h[j])
    sigma_mcmc = np.sqrt(np.diag(np.linalg.inv(-H)))[[names.index("qpar"), names.index("qper")]]
    np.testing.assert_allclose(sigma_mcmc, sigma_fisher, rtol=1e-3)
