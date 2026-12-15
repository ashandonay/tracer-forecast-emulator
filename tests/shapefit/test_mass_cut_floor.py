"""Covar rows whose halo mass cut has no solution are flagged.

`bao.core._hod_halo_props` returns the lower edge of its mass grid when the
halos above it cannot supply the requested density. `mass_cut_at_floor` tells
that from a solution, and the covar worker saves it per row.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

pytest.importorskip("desilike",
                    reason="needs the emulator env (~/miniconda3/envs/emulator/bin/python)")

from tracer_forecast_emulator.bao import core as bao_core  # noqa: E402
from tracer_forecast_emulator.shapefit import core  # noqa: E402
from tracer_forecast_emulator.shapefit import fourier_space as fs  # noqa: E402
from tracer_forecast_emulator.util import ntracers  # noqa: E402

# An LRG2 draw from the uniform prior box with sigma8 = 0.12.
LOW_SIGMA8 = {"N_tracers": 1335625.670422626, "omega_cdm": 0.019901418494930934,
              "omega_b": 0.021644041664113274, "h": 0.23764257661384508,
              "ln10A_s": 2.105327158637594, "n_s": 1.0186835555852556}


def test_flag_follows_the_density_the_halos_can_supply():
    """At the fiducial cosmology a DESI-like density is solved and an
    impossible one returns the floor."""
    cosmo = core.fiducial_cosmology()["cosmo"]
    fo = cosmo.get_fourier()

    def cut(nbar):
        return bao_core._hod_halo_props(nbar, 0.7, cosmo, fo, "LRG")[1]

    assert not bao_core.mass_cut_at_floor(cut(5e-4))
    assert bao_core.mass_cut_at_floor(cut(1e3))


def _worker(sample):
    task = (sample, "LRG2", None, None, dict(core.PARAM_DEFAULTS), None, "dr1",
            True, False, "fiducial")
    return fs._worker_run_fisher_targets(task)


@pytest.mark.parametrize("flag", [1.0, 0.0])
def test_worker_warns_on_a_flagged_row_only(monkeypatch, capsys, flag):
    out = {**dict.fromkeys(fs.TARGET_NAMES, 0.1), "kmax_eff": 0.2,
           "mass_cut_at_floor": flag}
    monkeypatch.setattr(fs, "covar_task", lambda task: out)
    assert _worker(LOW_SIGMA8)[3]["mass_cut_at_floor"] == flag
    printed = capsys.readouterr().out
    if flag:
        assert printed.count("WARNING LRG2: halo mass cut") == 1
        assert "omega_cdm=0.0199" in printed
    else:
        assert printed == ""


@pytest.mark.slow
@pytest.mark.parametrize("sample, flag", [
    (LOW_SIGMA8, 1.0),
    ({**core.FIDUCIAL_SAMPLE, "N_tracers": ntracers("LRG2")}, 0.0),
], ids=["low_sigma8", "fiducial"])
def test_worker_saves_the_flag_per_row(sample, flag):
    accepted, targets, tb, extras = _worker(sample)
    assert accepted is sample, tb
    assert len(targets) == len(fs.TARGET_NAMES)
    assert extras["mass_cut_at_floor"] == flag
    assert set(extras) == {"kmax_eff", "mass_cut_at_floor"}
