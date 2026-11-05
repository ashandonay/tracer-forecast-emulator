"""The BAO closure test must run the computation the training labels come from.

The closure compares our DR1 sigma against DESI's bao-recon. Until 2026-09-14
its analytic arms (`desi_reference._prod_fourier_targets`, and
`comparison_plots._gather_config`) called `core.build_bao_likelihood` with their
own arguments, not the label generators' -- so the closure scored a different
quantity from the one the emulator is trained on:

  * z_eff pinned to tracers.yaml in every path, where the generators derive it
    per sample through `util.effective_redshift`;
  * Fourier UNWINDOWED by default, where the labels are windowed (S106) -- a
    tens-of-percent difference (S101);
  * the config covariance rebuilt on a separate full likelihood instead of the
    generator's cached Bessel basis.

Both arms now build their task through `generate_covar_data` and run the body
of the label worker. Two tests hold that in place:

  1. wiring (fast, no forecast): what reaches `run_fisher` /
     `sigma_triplet` from the closure equals what reaches it from the
     generator's default task, and matches independently stated expectations;
  2. numbers (slow): closure sigma == label sigma, bit for bit, at the
     fiducial, for both frames (Fourier in both coordinate systems) and all
     six tracers.
"""
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
# Repo root only, for `import util`; see test_fourier_eval_windowed.py for why
# bao/ and shapefit/ must not go on sys.path.
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

TRACERS = ["BGS", "LRG1", "LRG2", "LRG3_ELG1", "ELG2", "QSO"]
# Stated, not imported from the code under test.
EXPECTED_KMAX_COV = 0.30
_TARGET_KEY = {"sigma_DH_over_rd": "DH_over_rs", "sigma_DM_over_rd": "DM_over_rs",
               "sigma_DV_over_rd": "DV_over_rs", "rho_DH_DM": "rho_DH_DM"}


def _generator_task(space, tracer, *extra):
    """The task `generate_covar_data --space <space> --tracer-bin <tracer>`
    builds for a base-model sample at DR1's N and the fiducial -- from the
    generator's PURE defaults, so a closure that overrode one would diverge.
    `extra` is further CLI arguments, e.g. ("--coords", "fiducial")."""
    import util
    from tracer_forecast_emulator.bao import core
    from tracer_forecast_emulator.bao import generate_covar_data as gcd
    args = gcd._build_arg_parser().parse_args(
        ["--space", space, "--tracer-bin", tracer, *extra])
    zrange, z_eff, param_defaults = gcd._task_inputs(args)
    worker, make_task = gcd._backend(args, zrange, z_eff, param_defaults)
    sample = {"N_tracers": float(util.ntracers(tracer, "dr1")),
              **core.FID_COSMOLOGY}
    return worker, make_task(sample)


class _Captured(Exception):
    """Stop at the compute boundary -- the arguments are the whole point."""


# None: both sides on their pure defaults, which are fiducial coordinates.
@pytest.mark.parametrize("coords", [None, "theta", "fiducial"])
@pytest.mark.parametrize("tracer", TRACERS)
def test_fourier_closure_calls_run_fisher_like_the_labels(monkeypatch, tracer, coords):
    import util
    from tracer_forecast_emulator.bao import desi_reference, fourier_space, windowed_cov

    calls = []

    def _fake_run_fisher(sample, **kw):
        calls.append((dict(sample), dict(kw)))
        raise _Captured

    sentinel = object()
    monkeypatch.setattr(fourier_space, "run_fisher", _fake_run_fisher)
    monkeypatch.setattr(windowed_cov, "bao_fit_wmatrix",
                        lambda *a, **k: sentinel, raising=False)
    # The kernel-presence guard is not under test; the kwargs are.
    monkeypatch.setattr(util, "thecov_kernel_path",
                        lambda *a, **k: Path(__file__))

    with pytest.raises(_Captured):
        desi_reference._prod_fourier_targets(tracer, coords=coords)
    extra = () if coords is None else ("--coords", coords)
    worker, task = _generator_task("fourier", tracer, *extra)
    _, _, tb = worker(task)[:3]
    assert tb is not None and "_Captured" in tb, tb

    (s_clo, kw_clo), (s_lab, kw_lab) = calls
    assert s_clo == s_lab
    assert kw_clo == kw_lab
    assert kw_clo["z_eff"] is None, "z_eff must be derived per sample, not pinned"
    assert kw_clo["windowed_cov"] is True and kw_clo["wmatrix"] is sentinel, (
        "the Fourier labels are windowed; so must the closure be")
    assert kw_clo["kmax_cov"] == pytest.approx(EXPECTED_KMAX_COV)
    assert kw_clo["coords"] == (coords or "fiducial")
    assert s_clo["N_tracers"] == pytest.approx(util.ntracers(tracer, "dr1"))


@pytest.mark.parametrize("tracer", TRACERS)
def test_config_closure_calls_sigma_triplet_like_the_labels(monkeypatch, tracer):
    import util
    from tracer_forecast_emulator.bao import config_space, desi_reference

    calls = []

    class _FakeGen:
        def sigma_triplet(self, **kw):
            calls.append(dict(kw))
            raise _Captured

    monkeypatch.setattr(config_space, "xi_sigma_generator",
                        lambda *a, **k: _FakeGen())

    with pytest.raises(_Captured):
        desi_reference._prod_config_targets(tracer)
    worker, task = _generator_task("config", tracer)
    _, _, tb = worker(task)[:3]
    assert tb is not None and "_Captured" in tb, tb

    kw_clo, kw_lab = calls
    assert kw_clo == kw_lab
    assert kw_clo["z_eff"] is None, "z_eff must be derived per sample, not pinned"
    assert kw_clo["N_tracers"] == pytest.approx(util.ntracers(tracer, "dr1"))


@pytest.mark.slow
@pytest.mark.parametrize("space", ["fourier", "fourier_theta", "config"])
@pytest.mark.parametrize("tracer", TRACERS)
def test_closure_sigma_equals_label_sigma(space, tracer):
    """Semantics: the closure's numbers ARE the labels' at the fiducial.
    'fourier' is the generator's default (fiducial coordinates);
    'fourier_theta' is `--coords theta`."""
    from tracer_forecast_emulator.bao import core, desi_reference
    coords = "theta" if space == "fourier_theta" else None
    try:
        closure = (desi_reference._prod_fourier_targets(tracer, coords=coords)
                   if space != "config" else desi_reference._prod_config_targets(tracer))
    except FileNotFoundError as exc:
        pytest.skip(f"needs the cached thecov kernels / DESI bundles: {exc}")
    worker, task = (_generator_task("fourier", tracer, "--coords", "theta")
                    if coords else _generator_task(space, tracer))
    _, label, tb = worker(task)[:3]
    assert tb is None, tb
    names = core.emulator_target_names(tracer, "dr1")
    got = [closure[_TARGET_KEY[n]] for n in names]
    # Exact: the same code on the same inputs. Any tolerance here would let an
    # argument drift of a few tenths of a percent (the size of the z_eff pin)
    # through unseen.
    assert got == list(label), dict(zip(names, zip(got, label)))


# ---------------------------------------------------------------------------
# The MCMC markers beside the closure Fisher series (bao/§124)
# ---------------------------------------------------------------------------
def _capture_build(monkeypatch):
    """Stop at the first build_bao_likelihood call and record its kwargs."""
    from tracer_forecast_emulator.bao import core
    seen = {}

    def _fake(**kw):
        seen.update(kw)
        raise _Captured

    monkeypatch.setattr(core, "build_bao_likelihood", _fake)
    return seen


def _derived(tracer):
    import util
    return util.effective_redshift(tracer, n_tracers=util.ntracers(tracer, "dr1"),
                                   data_release="dr1")


@pytest.mark.parametrize("tracer", TRACERS)
def test_fourier_mcmc_derives_z_eff(monkeypatch, tracer):
    from tracer_forecast_emulator.bao import core, mcmc
    seen = _capture_build(monkeypatch)
    fid = core.FID_COSMOLOGY
    with pytest.raises(_Captured):
        mcmc._sweep_fourier(
            tracer, ["analytic"], [42], 8, 10, 0.3, data_release="dr1",
            omega_m=fid["Om"], hrdrag=fid["hrdrag"], alpha_low=0.8,
            alpha_high=1.2, apmode_arg="auto", save_chain=None)
    assert seen["z_eff"] == _derived(tracer), (
        "Fourier chains must sit at the labels' derived z_eff, not tracers.yaml")


@pytest.mark.parametrize("tracer", TRACERS)
def test_config_mcmc_and_bundle_fisher_derive_z_eff(monkeypatch, tracer):
    from tracer_forecast_emulator.bao import config_space
    seen = _capture_build(monkeypatch)
    for build in (lambda: config_space.build_native_theory_mcmc(tracer, "qiso"),
                  lambda: config_space.bundle_fisher_sigmas(tracer)):
        seen.clear()
        with pytest.raises(_Captured):
            build()
        assert seen["z_eff"] == _derived(tracer)
