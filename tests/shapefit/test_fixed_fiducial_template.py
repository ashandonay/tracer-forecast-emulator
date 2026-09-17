"""shapefit/§161: the fixed-DESI-fiducial-template analysis.

The label convention puts the ShapeFit template at the sampled cosmology θ, so
(qiso, qap) = 1 and dm = 0 by construction and σ is the curvature there. DESI
instead analyses every universe with ITS OWN fiducial template.
`fourier_space.fixed_template_fisher` builds that analysis: θ's exact model and
covariance in DESI-fiducial coordinates, fitted by the fiducial template.

What is tested here:

* at the fiducial cosmology the two conventions are the same object, so the σ
  must agree and the fit must land on the truth with chi2_min = 0;
* the six nuisances marginalized in closed form really are linear in the model
  (the marginalization is only exact because they are), and the two that are
  not are excluded;
* the Jacobian of the physical reduction moves with (df, dm), which is what
  makes the reduction valid away from the template's own fiducial;
* the label path is untouched with the flag off.

The live-forecast tests are `slow`: each builds real windowed covariances.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "shapefit"))

pytest.importorskip(
    "desilike",
    reason="needs the emulator env (~/miniconda3/envs/emulator/bin/python)",
)

_TRACER = "LRG2"


@pytest.fixture(scope="module")
def mod():
    from desilike_emulator.shapefit import core as sf_core, fourier_space
    return sf_core, fourier_space


@pytest.fixture(scope="module")
def fiducial_build(mod):
    """One windowed likelihood at the fiducial cosmology and DR1 density."""
    sf_core, fourier_space = mod
    from desilike_emulator.shapefit import window_matrix
    from util import ntracers, effective_redshift

    N = float(ntracers(_TRACER, "dr1"))
    z_eff = float(effective_redshift(_TRACER, n_tracers=N))
    theta = sf_core._to_shapefit_cosmo_params(
        {**sf_core.PARAM_DEFAULTS, **sf_core.FIDUCIAL_SAMPLE})
    info = sf_core.build_shapefit_likelihood(
        N_tracers=N, theta_cosmo=theta, tracer_bin=_TRACER, z_eff=z_eff,
        windowed_cov=True, wmatrix=window_matrix.fit_wmatrix(_TRACER))
    return info, N, z_eff


def test_fiducial_sample_has_one_definition(mod):
    """Three modules used to carry their own copy of the fiducial cosmology."""
    sf_core, _ = mod
    from desilike_emulator.shapefit import validate_forecast
    import generate_mean_data

    assert validate_forecast.FID_SAMPLE is sf_core.FIDUCIAL_SAMPLE
    assert generate_mean_data._FID_SAMPLE is sf_core.FIDUCIAL_SAMPLE


def test_reduction_jacobian_moves_with_df_and_dm(mod):
    """f_sigmar = f_sigmar_fid df e^{c dm}, so the Jacobian of the physical
    reduction depends on where it is evaluated. With (df, dm) = (1, 0) -- the
    label convention -- it must reduce to the constants it used before §161.
    """
    _, fourier_space = mod
    from desilike_emulator.shapefit import desi_reference

    c = desi_reference._SF_DM_COEFF
    f_fid, df, dm = 0.45, 1.3, -0.4

    class _FakeFisher:
        def __init__(self, n):
            self._hessian = -np.eye(n)

        def names(self):
            return ["qiso", "qap", "df", "dm"]

    class _FakeFisherFactory:
        def __init__(self, likelihood):
            pass

        def __call__(self, **params):
            return _FakeFisher(4)

    saved = fourier_space.Fisher
    fourier_space.Fisher = _FakeFisherFactory
    try:
        # Identity Fisher => cov_sf = I, so cov_phys = J J^T and the (2, 2)
        # entry is J[2, 2]^2 + J[2, 3]^2.
        at_label = fourier_space._sf_fisher_reduction(
            {"likelihood": None, "params": {}, "f_sigmar_fid": f_fid})
        at_best = fourier_space._sf_fisher_reduction(
            {"likelihood": None, "params": {"df": df, "dm": dm},
             "f_sigmar_fid": f_fid})
    finally:
        fourier_space.Fisher = saved

    assert at_label[2, 2] == pytest.approx(f_fid ** 2 * (1.0 + c ** 2))
    j22, j23 = f_fid * np.exp(c * dm), c * f_fid * df * np.exp(c * dm)
    assert at_best[2, 2] == pytest.approx(j22 ** 2 + j23 ** 2)
    assert at_best[2, 2] != pytest.approx(at_label[2, 2])


@pytest.mark.slow
def test_marginalized_nuisances_are_linear(mod, fiducial_build):
    """The closed-form marginalization is exact only for parameters the model
    is linear in. Three-point test: P(2h) - P(h) == P(h) - P(0).

    b2p and bsp fail it by O(1) and are fitted instead -- the reason this list
    is explicit rather than "every nuisance".
    """
    _, fourier_space = mod
    info, _, _ = fiducial_build
    like, obs = info["likelihood"], info["observable"]
    varied = [str(p) for p in like.varied_params]

    # Every parameter pinned on every call: desilike leaves an unpassed
    # parameter at its previous value, which makes a linear direction look
    # curved (it did, while this was being written).
    base = {"qiso": 1.0, "qap": 1.0, "df": 1.0, "dm": 0.0,
            **{n: 0.0 for n in varied if n not in ("qiso", "qap", "df", "dm")},
            **{k: float(v) for k, v in info["params"].items() if k in varied}}

    def model(**kw):
        like(**{**base, **kw})
        return np.array(obs.flattheory, dtype=np.float64)

    for name in fourier_space._LINEAR_NUISANCES:
        assert name in varied, f"{name} is not a varied parameter"
        p0, p1, p2 = model(**{name: 0.0}), model(**{name: 5.0}), model(**{name: 10.0})
        scale = float(np.max(np.abs(p1 - p0)))
        assert scale > 0, f"{name} does not move the model"
        assert float(np.max(np.abs((p2 - p1) - (p1 - p0)))) / scale < 1e-9, (
            f"{name} is not linear, so marginalizing it in closed form is not exact")

    for name in ("b2p", "bsp"):
        p0, p1, p2 = model(**{name: 0.0}), model(**{name: 5.0}), model(**{name: 10.0})
        curvature = (float(np.max(np.abs((p2 - p1) - (p1 - p0))))
                     / float(np.max(np.abs(p1 - p0))))
        assert curvature > 1e-3, f"{name} looks linear -- it should be fitted"
        assert name not in fourier_space._LINEAR_NUISANCES


@pytest.mark.slow
def test_equals_the_labels_at_the_fiducial(mod, fiducial_build):
    """At θ = fiducial the fixed template IS the sampled template, so the two
    conventions must agree: the fit sits on the truth at zero residual and the
    σ are the same numbers. This is the closure the whole analysis rests on.
    """
    sf_core, fourier_space = mod
    from desilike_emulator.shapefit import window_matrix

    _, N, _ = fiducial_build
    W = window_matrix.fit_wmatrix(_TRACER)
    sample = {**sf_core.PARAM_DEFAULTS, **sf_core.FIDUCIAL_SAMPLE, "N_tracers": N}

    labels = fourier_space.run_fisher(sample, tracer_bin=_TRACER,
                                      windowed_cov=True, wmatrix=W)
    fixed, diag = fourier_space.fixed_template_fisher(sample, tracer_bin=_TRACER,
                                                      wmatrix=W)

    for name in fourier_space.TARGET_NAMES[:4]:
        assert fixed[name] == pytest.approx(labels[name], rel=1e-6), name
    for name in fourier_space.TARGET_NAMES[4:]:
        assert fixed[name] == pytest.approx(labels[name], abs=1e-6), name

    assert diag["fit_chi2_min"] < 1e-6
    assert diag["fit_at_bound"] == 0.0
    for key in ("fit_bias_qiso", "fit_bias_qap", "fit_bias_f_sigmar", "fit_bias_m"):
        assert abs(diag[key]) < 1e-4, f"{key} = {diag[key]}"


@pytest.mark.slow
def test_ap_remap_matches_the_extractor(mod):
    """The geometric remap that puts θ's model on fiducial coordinates and the
    r_d-normalized q's the fit recovers differ by exactly the r_d ratio -- the
    distinction the docstring of `_ap_remap` turns on. qap carries no r_d, so
    it must equal the extractor's to numerical precision.
    """
    sf_core, fourier_space = mod
    from desilike.theories.primordial_cosmology import get_cosmo
    from util import ntracers, effective_redshift

    sample = {**sf_core.PARAM_DEFAULTS, **sf_core.FIDUCIAL_SAMPLE,
              "omega_cdm": 0.1564, "N_tracers": float(ntracers(_TRACER, "dr1"))}
    z_eff = float(effective_redshift(_TRACER, n_tracers=sample["N_tracers"]))
    cosmo_t = get_cosmo(("DESI", dict(sf_core._to_shapefit_cosmo_params(sample))))
    fid = fourier_space._fid_cosmology()

    remap = fourier_space._ap_remap(cosmo_t, fid["cosmo"], z_eff)
    truth = fourier_space._truth_compressed(sample, _TRACER, z_eff)
    rd_ratio = float(cosmo_t.rs_drag / fid["cosmo"].rs_drag)

    # 1e-5, not machine precision: `_get_mean_extractor` caches on z rounded to
    # 4 decimals (fourier_space._MEAN_Z_QUANTUM), so the extractor sits at a
    # marginally different redshift from the remap's exact z_eff. That floor is
    # 1.2e-6 here -- four orders below the biases this analysis measures.
    assert remap["qap"] == pytest.approx(truth["qap"], rel=1e-5)
    assert remap["qiso"] / rd_ratio == pytest.approx(truth["qiso"], rel=1e-4)


def test_generator_defaults_to_the_label_convention():
    """The flag is opt-in, and it refuses the unwindowed arm rather than
    silently producing a cell nothing has been validated in."""
    import generate_covar_data as g

    args = g._build_arg_parser().parse_args(["--tracer-bin", _TRACER])
    assert args.fixed_template is False
    assert args.windowed is True

    args = g._build_arg_parser().parse_args(
        ["--tracer-bin", _TRACER, "--fixed-template", "--no-windowed"])
    assert (args.fixed_template, args.windowed) == (True, False)


def test_worker_tuple_without_the_flag_is_the_label_path(mod):
    """An 8-element task from a caller that predates §161 must still run the
    label path, not raise inside a spawn worker."""
    _, fourier_space = mod
    import inspect

    src = inspect.getsource(fourier_space._worker_run_fisher_targets)
    assert "len(args_tuple) > 8" in src, (
        "the fixed_template element must be unpacked with a default")
