"""bao/§126: one label-generator sample runs CLASS once for its cosmology.

desilike re-runs a template's initialize() each time a theory adopts it. When
`build_bao_likelihood` handed the template its cosmology as a ("DESI", theta)
tuple, every re-initialisation built a fresh Cosmology and repeated the full
linear-power CLASS run for identical parameters: 5 per config sample, 7 per
Fourier sample, 74-90% of the generator's time. Passing the Cosmology instance
reuses its computed engine. The labels are bit-identical either way (§126).

The count is of CLASS engines created for the SAMPLED parameters; engines for the
fixed DESI fiducial (window, volumes) only compute background and are cheap.
"""
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_BUNDLE_DIR = Path.home() / "data" / "desi" / "bao_dr1" / "likelihoods"
_OM = 0.2235  # away from the DESI fiducial, so its engines are distinguishable


def _sampled_engines(monkeypatch, space, tracer):
    import cosmoprimo.classy as cc
    from tracer_forecast_emulator.bao import core, generate_covar_data as g

    sample = {"N_tracers": 2.0e6, "Om": _OM, "hrdrag": 99.0}
    theta, _ = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **sample})
    sampled = round(float(core.get_cosmo(("DESI", dict(theta)))["Omega_cdm"]), 5)

    seen = []
    orig = cc.ClassEngine._set_classy

    def spy(self, params):
        seen.append(round(float(params["Omega_cdm"]), 5))
        return orig(self, params)

    monkeypatch.setattr(cc.ClassEngine, "_set_classy", spy)
    args = g._build_arg_parser().parse_args(
        ["--space", space, "--tracer-bin", tracer, "--cosmo-model", "base"])
    worker, make_task = g._backend(args, *g._task_inputs(args))
    _, _, tb = worker(make_task(sample))[:3]
    assert tb is None, tb
    return seen.count(sampled)


@pytest.mark.skipif(not (_BUNDLE_DIR.is_dir() and any(_BUNDLE_DIR.glob("*.h5"))),
                    reason="DESI DR1 correlation bundles not available")
def test_config_sample_runs_class_once(monkeypatch):
    assert _sampled_engines(monkeypatch, "config", "LRG2") == 1


@pytest.mark.slow
def test_fourier_sample_runs_class_once(monkeypatch):
    import util
    if not util.thecov_kernel_path("LRG2", 1.0, 0.01, "bao", 0.30).exists():
        pytest.skip("no BAO thecov kernel for LRG2")
    assert _sampled_engines(monkeypatch, "fourier", "LRG2") == 1
