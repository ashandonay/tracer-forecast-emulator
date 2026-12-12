"""The fit k_max ends where one-loop theory stops being a correction.

`core.loop_valid_kmax` turns the covariance theory's one-loop share into a
continuous k_max, and `fourier_space.loop_valid_cov_phys` interpolates the
labels' 4x4 between the two whole-bin builds around it. The fast tests pin the
rule and the interpolation on synthetic inputs; the slow one checks, on the
production build, that measuring the one-loop share leaves the theory as it
found it and that a fiducial sample keeps k_max = 0.2.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

pytest.importorskip("desilike",
                    reason="needs the emulator env (~/miniconda3/envs/emulator/bin/python)")

from tracer_forecast_emulator.shapefit import core  # noqa: E402
from tracer_forecast_emulator.shapefit import fourier_space as fs  # noqa: E402

K = np.arange(0.0125, 0.2, 0.005)          # the kernel grid's bin centers


def test_no_crossing_keeps_the_full_range():
    assert core.loop_valid_kmax(K, 0.4 * np.ones_like(K)) == pytest.approx(0.2)


def test_crossing_is_interpolated_and_offset_by_half_a_bin():
    r = np.where(K < 0.1, 0.3, 0.7)        # last good center 0.0975, first bad 0.1025
    # |r| rises 0.3 -> 0.7 across one bin, so it crosses 0.5 halfway: k* = 0.1
    assert core.loop_valid_kmax(K, r) == pytest.approx(0.1 + 0.0025)


def test_sign_does_not_matter():
    r = np.where(K < 0.1, -0.3, -0.7)
    assert core.loop_valid_kmax(K, r) == pytest.approx(0.1025)


def test_bins_below_the_fit_range_are_ignored():
    r = np.where(K < 0.02, 5.0, 0.1)       # the two padding bins are over tau
    assert core.loop_valid_kmax(K, r) == pytest.approx(0.2)


def test_floor_when_the_first_fit_bin_already_crosses():
    assert core.loop_valid_kmax(K, np.ones_like(K)) == pytest.approx(core.KMAX_FLOOR)


def test_kmax_follows_the_crossing_through_every_bin():
    # A ratio linear in k crosses tau at k* = 0.02 + tau / x, and the linear
    # interpolation recovers it exactly: k_max = k* + dk/2, with no step as
    # k* passes a bin center, clamped to [floor, 0.2] at the ends.
    for x in np.linspace(2.0, 60.0, 2001):
        k_star = 0.02 + core.LOOP_TAU / x
        want = min(max(k_star + 0.0025, core.KMAX_FLOOR), 0.2)
        if k_star > K[K < 0.2][-1]:      # past the last bin center: no crossing
            want = 0.2
        got = core.loop_valid_kmax(K, np.abs(K - 0.02) * x)
        assert got == pytest.approx(want, abs=1e-12), x


def _info(ratio):
    return {"loop_over_tree": (K[K >= 0.02], ratio[K >= 0.02]), "tag": "full"}


def test_cov_phys_is_untouched_and_nothing_rebuilt_without_a_crossing(monkeypatch):
    monkeypatch.setattr(fs, "_sf_fisher_reduction", lambda info: np.eye(4) * {"full": 1.0}[info["tag"]])

    def rebuild(km):
        raise AssertionError("no rebuild expected")
    cov, km = fs.loop_valid_cov_phys(_info(0.2 * np.ones_like(K)), rebuild)
    assert km == pytest.approx(0.2)
    np.testing.assert_array_equal(cov, np.eye(4))


def test_cov_phys_interpolates_between_the_bracketing_builds(monkeypatch):
    calls = []

    def reduce(info):
        return np.eye(4) * info["kmax"] if "kmax" in info else np.eye(4) * 0.2
    monkeypatch.setattr(fs, "_sf_fisher_reduction", reduce)

    def rebuild(km):
        calls.append(round(km, 6))
        return {"kmax": km}
    r = np.where(K < 0.1, 0.3, 0.7)        # k_max = 0.1025: halfway from 0.100 to 0.105
    cov, km = fs.loop_valid_cov_phys(_info(r), rebuild)
    assert km == pytest.approx(0.1025)
    assert calls == [0.1, 0.105]
    np.testing.assert_allclose(cov, np.eye(4) * 0.1025)


def test_full_range_covariance_is_not_reduced_when_the_range_is_cut(monkeypatch):
    # Where the loops cut the range, the full-range covariance can be the
    # non-positive-definite one: reducing it would raise.
    def reduce(info):
        if info.get("tag") == "full":
            raise AssertionError("full-range build reduced")
        return np.eye(4)
    monkeypatch.setattr(fs, "_sf_fisher_reduction", reduce)
    fs.loop_valid_cov_phys(_info(np.where(K < 0.1, 0.3, 0.7)), lambda km: {"kmax": km})


def test_loop_tau_none_is_the_fixed_range(monkeypatch):
    monkeypatch.setattr(fs, "_sf_fisher_reduction", lambda info: np.eye(4))
    cov, km = fs.loop_valid_cov_phys(_info(np.ones_like(K)), None, loop_tau=None)
    assert km == pytest.approx(0.2)


@pytest.mark.slow
def test_measuring_the_loops_leaves_the_build_unchanged():
    from tracer_forecast_emulator.util import ntracers
    sample = dict(omega_cdm=0.12, omega_b=0.02237, h=0.6736, ln10A_s=3.044,
                  n_s=0.9649, N_tracers=float(ntracers("LRG2", "dr1")))
    info = fs.build_prod_likelihood(sample, tracer_bin="LRG2")
    k, r = info["loop_over_tree"]
    assert np.max(np.abs(r)) < core.LOOP_TAU
    assert core.loop_valid_kmax(k, r) == pytest.approx(0.2)
    # The full-range covariance is the same build with or without the k_max
    # machinery: a shorter range is a slice of it, bin for bin.
    short = fs.build_prod_likelihood(sample, tracer_bin="LRG2", kmax=0.1)
    C, Cs = info["cov_components"]["C_gauss"], short["cov_components"]["C_gauss"]
    n_all, n = C.shape[0] // 2, Cs.shape[0] // 2
    idx = np.concatenate([np.arange(n), n_all + np.arange(n)])
    np.testing.assert_allclose(Cs, C[np.ix_(idx, idx)], rtol=1e-10)
