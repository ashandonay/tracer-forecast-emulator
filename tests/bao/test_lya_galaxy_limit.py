"""bao/lya.py's Fisher algebra reduces to core.py's galaxy Fisher (bao/§148).

`lya.bin_fisher` with a galaxy tracer's inputs -- b_F -> b1, beta_F -> f/b1,
noise_FF -> 1/nbar, no cross-correlation, core's post-recon Sigma, one bin of
core's survey volume, k in [0.02, 0.3] -- is the textbook BAO-only Fisher of
that tracer. It must agree with core.build_bao_likelihood's Fisher on the
unwindowed path with the Gaussian covariance only (cov_override=C_gauss), no FoG
and fixed Sigma. That checks the derivatives, the mode counting, the covariance
algebra and the noise handling of the code that produces the Lya forecast.

The two are not identical by construction: core fits the l = 0, 2 multipoles with
a marginalized broadband, while bin_fisher integrates every mu with BAO-only
derivatives, so bin_fisher is slightly TIGHTER (measured 2-5%). The sigma(N)
scaling depends only on the noise handling and must agree to ~1%. A factor of 2
error anywhere would show as ~40%.
"""
import numpy as np
import pytest

from tracer_forecast_emulator.bao import core, fourier_space as fs, lya
from tracer_forecast_emulator import util


def _core_sigmas(tracer, N, monkeypatch):
    seen = {}
    real = core.BaseFootprint

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)

    monkeypatch.setattr(core, "BaseFootprint", spy)
    theta, hrdrag = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    kw = dict(N_tracers=N, theta_cosmo=theta, hrdrag=hrdrag, tracer_bin=tracer,
              windowed_cov=False, float_sigma_bao=False, include_fog=False)
    info0 = core.build_bao_likelihood(**kw)
    footprint = dict(seen)
    info = core.build_bao_likelihood(**kw, cov_override=info0["cov_components"]["C_gauss"])
    C = np.linalg.inv(fs._q_fisher_from_bao_likelihood_info(info))
    s = np.sqrt(np.diag(C))
    return s, C[0, 1] / (s[0] * s[1]), info0, footprint


def _bin_fisher_sigmas(info0, footprint):
    from cosmoprimo import PowerSpectrumBAOFilter

    cosmo = core._fiducial_cosmo()
    z = float(info0["z_eff"])
    k = np.linspace(0.02, 0.3, 400)
    mu, wmu = np.polynomial.legendre.leggauss(64)
    K, MU = np.meshgrid(k, mu, indexing="ij")
    pk = cosmo.get_fourier().pk_interpolator(of="delta_cb").to_1d(z=z)
    pnw = PowerSpectrumBAOFilter(pk, engine="wallish2018", cosmo=cosmo,
                                 cosmo_fid=cosmo).smooth_pk_interpolator()
    p, n = np.asarray(pk(k)), np.asarray(pnw(k))
    wig = p - n
    b1 = float(info0["params"]["b1"])
    f = float(cosmo.growth_rate(z))
    volume = float(footprint["volume"])
    nbar = float(footprint["size"]) / volume
    F = lya.bin_fisher(K, MU, k, wmu, n, wig, np.gradient(wig, k), g2=1.0,
                       sigma_par=float(info0["params"]["sigmapar"]),
                       sigma_perp=float(info0["params"]["sigmaper"]),
                       b_F=b1, beta_F=f / b1, noise_FF=np.full(K.shape, 1.0 / nbar),
                       volume=volume, include_cross=False)
    C = np.linalg.inv(F)
    s = np.sqrt(np.diag(C))
    return s, C[0, 1] / (s[0] * s[1])


@pytest.mark.slow
@pytest.mark.parametrize("tracer", ["LRG2", "ELG2"])   # nbar P(0.14) ~ 2.7 and ~ 0.36
def test_bin_fisher_reduces_to_cores_galaxy_fisher(tracer, monkeypatch):
    N0 = util.dr1_ntracers(tracer)
    out = {}
    for r in (1.0, 0.5):
        sc, rho_c, info0, footprint = _core_sigmas(tracer, r * N0, monkeypatch)
        sl, rho_l = _bin_fisher_sigmas(info0, footprint)
        out[r] = (sc, sl)
        ratio = sl / sc
        assert np.all((ratio > 0.92) & (ratio <= 1.0)), (r, ratio)
        assert rho_l == pytest.approx(rho_c, abs=0.02)
    scale_core = out[0.5][0] / out[1.0][0]
    scale_lya = out[0.5][1] / out[1.0][1]
    np.testing.assert_allclose(scale_lya, scale_core, rtol=0.015)
