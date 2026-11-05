"""`generate_covar_data --coords` (bao/§143): fiducial coordinates by default
wherever they are built, theta on the paths they are not, and an explicit
`--coords fiducial` on such a path refused before any worker spawns.

The coordinates choose the quantity segment the labels are written to, so a
wrong default here would put a dataset in the wrong folder without anything
raising.
"""
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
# Repo root only, for `import util` (see test_fourier_eval_windowed.py).
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tracer_forecast_emulator.bao import generate_covar_data as g  # noqa: E402

# (extra CLI arguments, resolved coords, quantity). Stated, not derived.
CASES = [
    ((), "fiducial", "fourier_fidcoords"),
    (("--coords", "theta"), "theta", "fourier"),
    (("--coords", "fiducial"), "fiducial", "fourier_fidcoords"),
    (("--no-windowed",), "theta", "fourier"),
    (("--no-windowed", "--nz-slices-path", "slices.npz"), "theta", "fourier"),
    (("--fixed-template",), "theta", "fourier"),
    (("--tracer-bin", "Lya_QSO"), "theta", "fourier"),
    (("--space", "config"), "theta", "config"),
]


def _args(*extra):
    return g._build_arg_parser().parse_args(["--tracer-bin", "LRG2", *extra])


@pytest.mark.parametrize("extra, coords, quantity", CASES)
def test_default_coords_and_quantity(extra, coords, quantity):
    args = _args(*extra)
    assert g._quantity(args) == quantity
    assert args.coords == coords


def test_backend_resolves_coords_without_task_inputs():
    # `_backend` builds the task tuple; a caller that skips `_task_inputs`
    # must still ship resolved coordinates, not None.
    args = _args()
    _, make_task = g._backend(args, (0.6, 0.8), None, {})
    assert make_task({"N_tracers": 1.0})[11] == "fiducial"


@pytest.mark.parametrize("extra", [
    ("--no-windowed",),
    ("--fixed-template",),
    ("--space", "config"),
])
def test_explicit_fiducial_refused_where_not_built(monkeypatch, extra):
    monkeypatch.setattr(sys, "argv", ["generate_covar_data.py", "--tracer-bin", "LRG2",
                                      *extra, "--coords", "fiducial"])
    monkeypatch.setattr(g, "_backend", lambda *a, **k: pytest.fail(
        "reached the backend: the guard must stop before any worker is built"))
    with pytest.raises(SystemExit, match="--coords fiducial needs"):
        g.main()


def test_lya_is_refused_before_coordinates_matter(monkeypatch):
    # Lya_QSO is gated off in tracers.yaml, so the generator stops at start-up
    # whatever --coords says.
    monkeypatch.setattr(sys, "argv", ["generate_covar_data.py", "--tracer-bin", "Lya_QSO"])
    with pytest.raises(ValueError, match="unsupported"):
        g.main()
