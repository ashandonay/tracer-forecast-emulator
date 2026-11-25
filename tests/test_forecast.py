"""`forecast` and the package-root API.

The fast tests stub the label generator to pin `forecast`'s own logic: which
quantity it defaults to, that unspecified cosmology comes from
`fiducial_sample`, that an unknown parameter raises, and that the worker's
failure contract surfaces as an exception. The slow test runs the real
generators and checks `forecast` against `get_pipeline`'s ground truth bit for
bit. eval.py scores against `forecast`, but `get_pipeline` still builds its own
copy of the label configuration (plotting sweeps read it, with its bookkeeping
keys), so the two are independent constructions, and this is where drift
between them shows up.
"""

import subprocess
import sys

import pytest

import tracer_forecast_emulator as tfe
from tracer_forecast_emulator import util

FID = {"Ok": 0.0, "w0": -1.0, "wa": 0.0, "Om": 0.3152, "hrdrag": 99.08}
TARGETS = ["sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM"]


@pytest.fixture
def stub(monkeypatch):
    calls = {"backend": [], "samples": []}

    def backend(analysis, quantity, tracer):
        calls["backend"].append((analysis, quantity, tracer))

        def worker(task):
            sample = task[0]
            calls["samples"].append(sample)
            if sample["N_tracers"] < 0:
                return None, None, "Traceback: boom"
            return sample, [sample["N_tracers"], sample["Om"], -0.4], None, {}

        return worker, lambda s: (s, tracer), TARGETS

    monkeypatch.setattr(util, "_label_backend", backend)
    monkeypatch.setattr(util, "fiducial_sample", lambda analysis: dict(FID))
    return calls


def test_fills_fiducial_and_overrides(stub):
    out = util.forecast("bao", "LRG2", 1e6, Om=0.29)
    assert out == {"sigma_DH_over_rd": 1e6, "sigma_DM_over_rd": 0.29, "rho_DH_DM": -0.4}
    assert stub["samples"] == [{**FID, "Om": 0.29, "N_tracers": 1e6}]
    assert all(isinstance(v, float) for v in out.values())


def test_default_quantities(stub):
    util.forecast("bao", "LRG2", 1e6)
    util.forecast("bao", "Lya_QSO", 1e6)
    util.forecast("shapefit", "LRG2", 1e6)
    util.forecast("bao", "LRG2", 1e6, quantity="config")
    assert stub["backend"] == [("bao", "fourier", "LRG2"), ("bao", "lya", "Lya_QSO"),
                               ("shapefit", "covar", "LRG2"), ("bao", "config", "LRG2")]


def test_rejects_unknown_parameter_and_analysis(stub):
    with pytest.raises(ValueError, match=r"unknown bao cosmology parameters \['omega_cdm'\]"):
        util.forecast("bao", "LRG2", 1e6, omega_cdm=0.12)
    with pytest.raises(ValueError, match="analysis must be"):
        util.forecast("bbn", "LRG2", 1e6)
    assert stub["samples"] == []


def test_worker_failure_raises(stub):
    with pytest.raises(RuntimeError, match="boom"):
        util.forecast("bao", "LRG2", -1.0)


def test_label_backend_rejects_non_label_quantities():
    # 'covar' is a bao eval quantity (unwindowed Fourier), not a label set.
    with pytest.raises(ValueError, match="training-label quantity"):
        util._label_backend("bao", "covar", "LRG2")
    with pytest.raises(ValueError, match="'covar_thetacoords' labels"):
        util._label_backend("shapefit", "mean", "LRG2")


def test_package_root_is_lazy():
    code = ("import sys, tracer_forecast_emulator as t; "
            "heavy = [m for m in ('torch', 'jax', 'desilike', 'tracer_forecast_emulator.util') "
            "if m in sys.modules]; print(heavy); assert not heavy, heavy; "
            "assert set(t.__all__) <= set(dir(t))")
    subprocess.run([sys.executable, "-c", code], check=True)
    assert tfe.forecast is util.forecast
    assert tfe.predict is util.predict
    with pytest.raises(AttributeError):
        tfe.no_such_name


@pytest.mark.slow
@pytest.mark.parametrize("analysis,quantity,tracer,cosmo", [
    ("bao", "fourier", "LRG2", {"Om": 0.30, "hrdrag": 100.0}),
    ("bao", "config", "LRG2", {"Om": 0.30, "hrdrag": 100.0}),
    ("shapefit", "covar", "LRG2", {"omega_cdm": 0.115, "h": 0.68}),
    ("shapefit", "covar_thetacoords", "LRG2", {"omega_cdm": 0.115, "h": 0.68}),
])
def test_forecast_equals_get_pipeline_ground_truth(analysis, quantity, tracer, cosmo):
    N = 1.5e6
    got = util.forecast(analysis, tracer, N, quantity=quantity, **cosmo)
    priors, names, fn, setup = util.get_pipeline(analysis, quantity, tracer_bin=tracer)
    fid = util.fiducial_sample(analysis)
    sample = {"N_tracers": N, **{p: cosmo.get(p, fid[p]) for p in priors if p != "N_tracers"}}
    want = fn(setup, sample)
    assert list(got) == list(names)
    assert {k: got[k] for k in names} == {k: float(want[k]) for k in names}
