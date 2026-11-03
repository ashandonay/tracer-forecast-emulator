"""S145: the cosmology-aware density rescale in `bao/windowed_cov.py`.

The kernels are frozen in the fiducial frame, so a design point at another
cosmology carries a comoving density off by dV_fid/dV_new(z). These check the
two properties that make folding it into the shot-noise rescale safe.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load_bao(name):
    """Import a bao/ module BY PATH, never via sys.path.

    `bao/` and `shapefit/` both define mcmc, core, fourier_space,
    desi_reference, comparison_plots, model and three more -- nine colliding
    names. Putting either directory on sys.path shadows the other's modules
    silently, and the symptom never looks like a name collision: this file's
    earlier `sys.path.insert` made an unrelated test import bao/mcmc.py and fail
    with a GLIBCXX library error. `shapefit/core.py:_load_bao_module` exists for
    the same reason and states it: "bao/ is deliberately kept off sys.path,
    because both analyses have a `fourier_space` and whichever directory came
    first would win."

    Registered under a `bao_` prefix so it cannot collide even in sys.modules.
    """
    key = f"bao_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, _ROOT / "bao" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def test_jacobian_is_one_at_the_fiducial():
    """DESI() against itself must give exactly 1, or every fiducial number moves."""
    wc = _load_bao("windowed_cov")
    from cosmoprimo.fiducial import DESI
    z = np.linspace(0.1, 2.1, 41)
    j = wc._nz_jacobian(z, DESI())
    assert np.allclose(j, 1.0, atol=1e-10), f"max dev {np.abs(j - 1).max():.2e}"


def test_jacobian_matches_the_volume_ratio():
    """Integrating dV_fid/dV_new over a shell must reproduce V_fid/V_new."""
    wc = _load_bao("windowed_cov")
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
    wc = _load_bao("windowed_cov")
    from cosmoprimo.fiducial import DESI
    c = DESI()
    lower = c.clone(omega_cdm=c["omega_cdm"] * 0.5)
    j = wc._nz_jacobian(np.array([0.1, 2.1]), lower)
    assert abs(j[1] / j[0] - 1.0) > 0.1, (
        f"J varies by only {100 * abs(j[1] / j[0] - 1):.1f}% across 0.1<z<2.1; "
        "if this ever becomes flat a scalar rescale would suffice")


def _randoms():
    rng = np.random.default_rng(0)
    return rng.uniform(1e-5, 4e-4, 500), rng.uniform(0.5, 1.5, 500), 1e4


def test_ratio_reduces_to_the_1d_form_when_j_is_one():
    """The 2-D branch with J=1 must reproduce the 1-D algebra it generalises."""
    wc = _load_bao("windowed_cov")
    nx, w, p0 = _randoms()
    N = 0.7
    t = w / (1.0 + nx * N * p0) ** 2
    one_d = N * float((nx * t).sum()) / float(t.sum())
    assert wc._i22_over_i12(nx, w, p0, N) == one_d
    assert wc._i22_over_i12(nx, w, p0, N, np.ones_like(nx)) == pytest.approx(one_d, rel=1e-12)


def test_cosmology_moves_the_density_not_the_weights():
    """bao/§136. A uniform J is a pure relabelling: the galaxies, and so their
    FKP weights, are unchanged, and I22/I12 scales by exactly J. Putting J
    into w_FKP with P0 left in fiducial units breaks this."""
    wc = _load_bao("windowed_cov")
    nx, w, p0 = _randoms()
    for N, j in ((1.0, 0.47), (0.7, 1.5)):
        base = wc._i22_over_i12(nx, w, p0, N)
        assert wc._i22_over_i12(nx, w, p0, N, np.full_like(nx, j)) == pytest.approx(j * base, rel=1e-12)


def test_flat_jacobian_is_the_chi_form_exactly():
    """D_M = chi in a flat background, but cosmoprimo computes the two
    separately (~2e-7 apart); a flat cosmology must keep the chi form bit for
    bit, or every flat rebuilt-kernel reference moves."""
    wc = _load_bao("windowed_cov")
    from cosmoprimo.fiducial import DESI
    c = DESI().clone(Omega_m=0.2088, w0_fld=-2.2418, wa_fld=1.7052)
    zg = np.linspace(1e-4, 5.0, 5001)

    def chi_dchi(cc):
        chi = np.asarray(cc.comoving_radial_distance(zg), dtype=np.float64)
        return chi, np.gradient(chi, zg)

    (cf, df), (cn, dn) = chi_dchi(DESI()), chi_dchi(c)
    z = np.linspace(0.1, 2.1, 41)
    assert np.array_equal(wc._nz_jacobian(z, c),
                          np.interp(z, zg, (cf / cn) ** 2 * (df / dn)))


def test_curved_jacobian_matches_the_curved_volume_ratio():
    """With Omega_k the volume element is D_M^2 dchi (bao/§140's Omega_k
    references), not chi^2 dchi."""
    wc = _load_bao("windowed_cov")
    from cosmoprimo.fiducial import DESI
    c, closed = DESI(), DESI().clone(Omega_m=0.2966, Omega_k=-0.2275)
    zg = np.linspace(0.1, 0.4, 2001)       # BGS

    def dVdz(cc):
        chi = np.asarray(cc.comoving_radial_distance(zg))
        return np.asarray(cc.comoving_angular_distance(zg)) ** 2 * np.gradient(chi, zg)

    direct = np.trapz(dVdz(c), zg) / np.trapz(dVdz(closed), zg)
    j = wc._nz_jacobian(zg, closed)
    weighted = np.trapz(j * dVdz(closed), zg) / np.trapz(dVdz(closed), zg)
    assert weighted == pytest.approx(direct, rel=1e-5)
