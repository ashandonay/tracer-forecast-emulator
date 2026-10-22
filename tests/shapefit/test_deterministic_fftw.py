"""shapefit/§165: FFTW plans are never chosen by timing.

velocileptors (REPT's engine) builds its FFTs with `pyfftw.FFTW(...)` and no
`flags`, i.e. FFTW_MEASURE, which times candidate algorithms and keeps the
fastest. Under CPU load a different algorithm can win, and it rounds
differently: 12 concurrent builds of one forecast gave 6 distinct answers, and a
regression baseline taken beside three other dumps disagreed with its own
repeat on 672 arrays. `shapefit.core` rewrites the plan flags to FFTW_ESTIMATE
on import. These tests pin that, cheaply -- the load test itself is too slow
and too machine-dependent to run in the suite.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

pytest.importorskip("desilike",
                    reason="needs the emulator env (~/miniconda3/envs/emulator/bin/python)")
pyfftw = pytest.importorskip("pyfftw")


@pytest.fixture(scope="module")
def arrays():
    from tracer_forecast_emulator.shapefit import core  # noqa: F401  (installs the wrapper)
    return (pyfftw.empty_aligned(64, dtype="float64"),
            pyfftw.empty_aligned(33, dtype="complex128"))


def test_importing_shapefit_core_installs_the_wrapper(arrays):
    assert getattr(pyfftw.FFTW, "_deterministic_plans", False), (
        "shapefit.core must make FFTW planning deterministic before any "
        "velocileptors theory is built")


@pytest.mark.parametrize("requested, expected", [
    (None, ("FFTW_ESTIMATE",)),                          # velocileptors: no flags
    (("FFTW_MEASURE",), ("FFTW_ESTIMATE",)),              # explicit timing planner
    (("FFTW_EXHAUSTIVE",), ("FFTW_ESTIMATE",)),
    (("FFTW_DESTROY_INPUT", "FFTW_PATIENT"),              # other flags survive
     ("FFTW_ESTIMATE", "FFTW_DESTROY_INPUT")),
])
def test_timing_planners_become_estimate(arrays, requested, expected):
    a, b = arrays
    kwargs = {} if requested is None else {"flags": requested}
    assert tuple(pyfftw.FFTW(a, b, **kwargs).flags) == expected


def test_reinstalling_does_not_double_wrap(arrays):
    from tracer_forecast_emulator.shapefit import core
    wrapper = pyfftw.FFTW
    core._deterministic_fftw_plans()
    assert pyfftw.FFTW is wrapper
    assert not getattr(pyfftw.FFTW.__wrapped__, "_deterministic_plans", False)
