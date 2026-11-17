"""σ(D_V/r_d) from the anisotropic (σ_DH, σ_DM, ρ) block: `util.sigma_dv_over_rd`.

The talk layout of `plotting/check_nz_scaling.py` puts one σ per BAO tracer on
an axis, and for the anisotropic bins that σ is D_V, which no generator emits:
the labels are (σ_DH, σ_DM, ρ). The combination is rebuilt from them, so it has
to agree with the two places the pipeline already forms it -- the label-side
`fourier_space._cov_to_sigma_triplet` (from the 2×2 covariance) and the DESI
side `desi_reference._triplet_from_recon_cov` (from bao-recon's q covariance).
If it did not, the DESI marker and the forecast curve would be different
quantities on one axis.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
# Repo root only, for `import util` (see test_fourier_eval_windowed.py).
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from util import sigma_dv_over_rd  # noqa: E402

# LRG2-like fiducial D/r_d at z = 0.706 (DESI 2024 V Table 11).
_Z, _DM, _DH = 0.706, 17.6976, 20.1727
_DV = (_Z * _DM * _DM * _DH) ** (1.0 / 3.0)


def _jacobian_sigma(s_dh, s_dm, rho, dh=_DH, dm=_DM, z=_Z):
    """Linear propagation through D_V = (z D_M^2 D_H)^(1/3), by finite differences."""
    dv = lambda h, m: (z * m * m * h) ** (1.0 / 3.0)     # noqa: E731
    eps = 1e-6
    J = np.array([(dv(dh * (1 + eps), dm) - dv(dh * (1 - eps), dm)) / (2 * eps * dh),
                  (dv(dh, dm * (1 + eps)) - dv(dh, dm * (1 - eps))) / (2 * eps * dm)])
    C = np.array([[s_dh ** 2, rho * s_dh * s_dm], [rho * s_dh * s_dm, s_dm ** 2]])
    return float(np.sqrt(J @ C @ J))


@pytest.mark.parametrize("rho", [-0.6, -0.4, 0.0, 0.3, 0.9])
def test_matches_linear_propagation(rho):
    s_dh, s_dm = 0.51, 0.26
    got = sigma_dv_over_rd(s_dh, s_dm, rho, _DH, _DM, _DV)
    assert got == pytest.approx(_jacobian_sigma(s_dh, s_dm, rho), rel=1e-8)


def test_isotropic_limit():
    """Fully correlated, equal fractional errors: D_V moves by the same fraction."""
    frac = 0.013
    got = sigma_dv_over_rd(frac * _DH, frac * _DM, 1.0, _DH, _DM, _DV)
    assert got == pytest.approx(frac * _DV, rel=1e-12)


def test_broadcasts_over_rows():
    s_dh = np.array([0.6, 0.5, 0.4])
    s_dm = np.array([0.3, 0.25, 0.2])
    rho = np.array([-0.45, -0.42, -0.40])
    got = sigma_dv_over_rd(s_dh, s_dm, rho, _DH, _DM, _DV)
    assert got.shape == (3,)
    for i in range(3):
        assert got[i] == pytest.approx(
            sigma_dv_over_rd(s_dh[i], s_dm[i], rho[i], _DH, _DM, _DV), rel=1e-14)


def test_matches_label_side_triplet():
    """Same number as `fourier_space._cov_to_sigma_triplet` from the 2×2 cov."""
    fourier_space = pytest.importorskip("tracer_forecast_emulator.bao.fourier_space")
    s_dh, s_dm, rho = 0.512, 0.262, -0.40
    targets = {
        "cov_DH_over_rd_DH_over_rd": s_dh ** 2,
        "cov_DH_over_rd_DM_over_rd": rho * s_dh * s_dm,
        "cov_DM_over_rd_DM_over_rd": s_dm ** 2,
        "DH_over_rd_fid": _DH, "DM_over_rd_fid": _DM, "DV_over_rd_fid": _DV,
    }
    ref = fourier_space._cov_to_sigma_triplet(targets)[2]
    assert sigma_dv_over_rd(s_dh, s_dm, rho, _DH, _DM, _DV) == pytest.approx(ref, rel=1e-12)


@pytest.mark.parametrize("tracer", ["LRG1", "LRG2", "LRG3_ELG1", "ELG2"])
def test_matches_desi_side_triplet(tracer):
    """DESI's own σ(D_V) (from the full q covariance) equals the combination of
    its σ_DH, σ_DM, ρ -- so the talk figure's DESI marker and forecast curve
    are the same quantity."""
    desi_reference = pytest.importorskip("tracer_forecast_emulator.bao.desi_reference")
    path = desi_reference._LIK_DIR / desi_reference._BAO_RECON_FILE[tracer]
    if not path.exists():
        pytest.skip(f"needs the DESI bao-recon bundle: {path}")
    from util import desi_dr1_stat_sigmas
    fid = {"DH_over_rd_fid": _DH, "DM_over_rd_fid": _DM, "DV_over_rd_fid": _DV}
    d = desi_dr1_stat_sigmas("bao", tracer, fid)
    got = sigma_dv_over_rd(d["sigma_DH_over_rd"], d["sigma_DM_over_rd"],
                           d["rho_DH_DM"], _DH, _DM, _DV)
    assert got == pytest.approx(d["sigma_DV_over_rd"], rel=1e-10)


def test_talk_representative_sigma():
    """The talk layout's pick: D_V combined on anisotropic bins, read directly on
    isotropic ones, and a DH/DM request on an isotropic bin falls back to D_V."""
    from plotting.check_nz_scaling import representative_sigma

    extras = {"DH_over_rd_fid": np.array([_DH, _DH]),
              "DM_over_rd_fid": np.array([_DM, _DM]),
              "DV_over_rd_fid": np.array([_DV, _DV])}
    aniso = ["sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM"]
    y = np.array([[0.5, 0.25, -0.4], [0.4, 0.2, -0.4]])
    sig, key = representative_sigma("bao", "DV", aniso, y, extras)
    assert key == "sigma_DV_over_rd"
    np.testing.assert_allclose(sig, sigma_dv_over_rd(y[:, 0], y[:, 1], y[:, 2], _DH, _DM, _DV))
    sig, key = representative_sigma("bao", "DM", aniso, y, extras)
    assert key == "sigma_DM_over_rd" and np.array_equal(sig, y[:, 1])

    iso = ["sigma_DV_over_rd"]
    yi = np.array([[0.13], [0.11]])
    for choice in ("DV", "DH"):
        sig, key = representative_sigma("bao", choice, iso, yi, {})
        assert key == "sigma_DV_over_rd" and np.array_equal(sig, yi[:, 0])
