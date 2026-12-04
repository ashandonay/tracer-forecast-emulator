"""`generate_covar_data --space fourier` writes DESI's fiducial-coordinate labels.

The Fourier labels have one coordinate system, so the generator has no
`--coords`, and the forecasts that exist only in theta's coordinates (the
unwindowed and sliced-n(z) covariances, the fixed-template fit, a Fourier
Lya_QSO) are not label options: their flags are gone or refused before any
worker spawns. The quantity names the folder the labels are written to, so a
wrong one would put a dataset in the wrong place without anything raising.
"""
import sys

import pytest

from tracer_forecast_emulator.bao import generate_covar_data as g  # noqa: E402


def _args(*extra):
    return g._build_arg_parser().parse_args(["--tracer-bin", "LRG2", *extra])


@pytest.mark.parametrize("extra, quantity", [
    ((), "fourier"),
    (("--space", "config"), "config"),
    (("--space", "config", "--fixed-template"), "config"),
])
def test_quantity(extra, quantity):
    assert g._quantity(_args(*extra)) == quantity


@pytest.mark.parametrize("flag", [
    ("--coords", "theta"), ("--coords", "fiducial"), ("--no-windowed",),
    ("--windowed",), ("--nz-slices-path", "slices.npz"),
])
def test_theta_only_flags_are_gone(flag):
    with pytest.raises(SystemExit):
        _args(*flag)


def test_task_is_the_production_cell():
    # Windowed, unsliced, template at theta, fiducial coordinates: the fields
    # `fourier_space.fisher_sigma_task` reads.
    _, make_task = g._backend(_args(), (0.6, 0.8), None, {})
    task = make_task({"N_tracers": 1.0})
    assert (task[6], task[8], task[10], task[11]) == (None, True, False, "fiducial")


@pytest.mark.parametrize("extra, match", [
    (("--fixed-template",), "--fixed-template is --space config only"),
    (("--tracer-bin", "Lya_QSO"), "--space lya"),
])
def test_theta_only_fourier_paths_refused_before_any_worker(extra, match):
    with pytest.raises(SystemExit, match=match):
        g._backend(_args(*extra), (0.6, 0.8), None, {})


def test_lya_is_refused_at_start_up(monkeypatch):
    # Lya_QSO is gated off in tracers.yaml for the galaxy path, so the
    # generator stops at start-up.
    monkeypatch.setattr(sys, "argv", ["generate_covar_data.py", "--tracer-bin", "Lya_QSO"])
    with pytest.raises(ValueError, match="unsupported"):
        g.main()
