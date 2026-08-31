"""S145: the cosmology-aware density rescale in `bao/windowed_cov.py`.

The kernels are frozen in the fiducial frame, so a design point at another
cosmology carries a comoving density off by dV_fid/dV_new(z). These check the
two properties that make folding it into the shot-noise rescale safe.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bao"))


def test_jacobian_is_one_at_the_fiducial():
    """DESI() against itself must give exactly 1, or every fiducial number moves."""
    import windowed_cov as wc
    from cosmoprimo.fiducial import DESI
    z = np.linspace(0.1, 2.1, 41)
    j = wc._nz_jacobian(z, DESI())
    assert np.allclose(j, 1.0, atol=1e-10), f"max dev {np.abs(j - 1).max():.2e}"


def test_jacobian_matches_the_volume_ratio():
    """Integrating dV_fid/dV_new over a shell must reproduce V_fid/V_new."""
    import windowed_cov as wc
    from cosmoprimo.fiducial import DESI
    c = DESI()
    lower = c.clone(omega_cdm=c["omega_cdm"] * 0.8)
    z1, z2 = 0.8, 2.1                      # QSO, the widest bin
    zg = np.linspace(z1, z2, 2001)

    def dVdz(cc):
        chi = np.asarray(cc.comoving_radial_distance(zg))
        return chi ** 2 * np.gradient(chi, zg)

    # V_fid/V_new from the shells directly...
    direct = np.trapz(dVdz(c), zg) / np.trapz(dVdz(lower), zg)
    # ...against the dV_new-weighted mean of the pointwise Jacobian.
    j = wc._nz_jacobian(zg, lower)
    weighted = np.trapz(j * dVdz(lower), zg) / np.trapz(dVdz(lower), zg)
    assert weighted == pytest.approx(direct, rel=1e-6)


def test_jacobian_varies_across_a_redshift_range():
    """The whole point: it is NOT a scalar, so `n_factor` cannot absorb it."""
    import windowed_cov as wc
    from cosmoprimo.fiducial import DESI
    c = DESI()
    lower = c.clone(omega_cdm=c["omega_cdm"] * 0.5)
    j = wc._nz_jacobian(np.array([0.1, 2.1]), lower)
    assert abs(j[1] / j[0] - 1.0) > 0.1, (
        f"J varies by only {100 * abs(j[1] / j[0] - 1):.1f}% across 0.1<z<2.1; "
        "if this ever becomes flat a scalar rescale would suffice")


def test_ratio_reduces_to_the_1d_form_when_j_is_one():
    """The 2-D branch with J=1 must reproduce the 1-D algebra it generalises."""
    rng = np.random.default_rng(0)
    nx = rng.uniform(1e-5, 4e-4, 500)
    w = rng.uniform(0.5, 1.5, 500)
    p0, N = 1e4, 0.7

    def one_d(n):
        t = w / (1.0 + nx * n * p0) ** 2
        return n * float((nx * t).sum()) / float(t.sum())

    def two_d(n, j):
        nz = nx * n * j
        t = w / (1.0 + nz * p0) ** 2
        return float((nz * t).sum()) / float(t.sum())

    assert two_d(N, 1.0) == pytest.approx(one_d(N), rel=1e-12)
    assert (one_d(1.0) / one_d(N)) == pytest.approx(
        two_d(1.0, 1.0) / two_d(N, 1.0), rel=1e-12)
