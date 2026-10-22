"""bao/§128 cleanup guards.

1. Config space is DR1-only (DESI DR1 correlation bundles) and must say so, rather
   than accept another `data_release` and quietly compute DR1.
2. The config generator no longer builds n(z) slices: its FKP moments come from the
   vendored randoms-derived table, and a missing table raises instead of falling
   back to a sky-averaged slice sum it no longer has.
"""
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def test_config_space_refuses_non_dr1():
    from tracer_forecast_emulator.bao import config_space as cs
    with pytest.raises(NotImplementedError, match="dr1"):
        cs._require_dr1("dr2", "test")
    cs._require_dr1("dr1", "test")
    cs._require_dr1("DR1", "test")


def test_cli_config_dr2_fails_before_spawning_workers():
    from tracer_forecast_emulator.bao import generate_covar_data as g
    args = g._build_arg_parser().parse_args(
        ["--space", "config", "--tracer-bin", "LRG2", "--data-release", "dr2"])
    # Not through _task_inputs: tracers.yaml has no dr2 blocks yet, which raises
    # earlier for its own reason. The config guard must hold on its own.
    with pytest.raises(NotImplementedError, match="dr1"):
        g._backend(args, (0.6, 0.8), None, {})


def test_fkp_integrals_without_slices_raises_when_no_table():
    from tracer_forecast_emulator.bao import fkp_analytic_cov as f
    with pytest.raises(ValueError):
        f._fkp_integrals(None)
    with pytest.raises(RuntimeError, match="refusing to fall back"):
        f._fkp_integrals(None, tracer_bin="NO_SUCH_TRACER")


def test_fkp_integrals_without_slices_uses_the_table():
    from tracer_forecast_emulator.bao import fkp_analytic_cov as f
    assert f._fkp_integrals(None, tracer_bin="LRG2", n_factor=1.3) == \
        f._fkp_integrals_from_table("LRG2", 1.3)
