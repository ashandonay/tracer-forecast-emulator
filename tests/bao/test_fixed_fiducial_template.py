"""The fixed-DESI-fiducial-template analysis, in both frames.

`--fixed-template` (the config generator) / `fixed_template=True` (either frame's
worker) forecasts the measurement DESI's pipeline
makes of universe θ: DESI's fiducial template and frame fitted to θ's data vector,
σ from the Fisher at that fit with Table 5's α box. It is NOT the label default
(template at θ stays the default). Pinned here:

1. At the fiducial the fixed-template analysis IS the template-at-θ one:
   same σ, χ²_min = 0, no α bias.
2. The fit is a fit: data made by the fiducial template itself at a shifted α is
   recovered exactly, at χ² = 0.
3. Off the fiducial the α bias and χ²_min come back per sample, and the worker
   hands them to the dataset as diagnostics.
4. `save_dataset` splits extras with the same rows as x/y, and x/y are split
   exactly as they are without extras.
5. The quoted σ is the posterior with Table 5's flat α box: the Fisher's where the
   BAO is detected, the box's spread (0.4/√12) where the Fisher has no information,
   and never divergent.
"""
from pathlib import Path

import numpy as np
import pytest


_BUNDLE_DIR = Path.home() / "data" / "desi" / "bao_dr1" / "likelihoods"
needs_bundles = pytest.mark.skipif(
    not (_BUNDLE_DIR.is_dir() and any(_BUNDLE_DIR.glob("*.h5"))),
    reason="DESI DR1 correlation bundles not available")


@needs_bundles
@pytest.mark.parametrize("tracer", ["LRG2", "QSO"])
def test_fixed_template_equals_old_convention_at_fiducial(tracer):
    from tracer_forecast_emulator.bao import config_space as cs
    gen = cs.xi_sigma_generator(tracer)
    new = gen.sigma_triplet(fixed_template=True)
    old = gen.sigma_triplet()
    # Not bit-equal: the quoted posterior is flat in (α_iso, α_AP), as DESI samples
    # it, and that prior's Jacobian into (q∥, q⊥) moves σ by <=5e-4 at DR1.
    for k in ("DH_over_rs", "DM_over_rs", "DV_over_rs"):
        assert new[k] == pytest.approx(old[k], rel=1e-3), k
    if "rho_DH_DM" in old:
        assert new["rho_DH_DM"] == pytest.approx(old["rho_DH_DM"], abs=1e-3)
    assert new["chi2_min"] == pytest.approx(0.0, abs=1e-12)
    for k in ("alpha_bias_par", "alpha_bias_per", "alpha_bias_iso"):
        if k in new:
            assert abs(new[k]) < 1e-10, k


@needs_bundles
def test_fit_recovers_alpha_from_its_own_template():
    from tracer_forecast_emulator.bao import config_space as cs, core
    gen = cs.xi_sigma_generator("LRG2")
    N = gen._N_fid
    from tracer_forecast_emulator import util
    z = float(util.effective_redshift("LRG2", n_tracers=N))
    info = core.build_bao_likelihood(
        N_tracers=N, theta_cosmo=gen._theta_fid, hrdrag=gen._hrdrag_fid, cosmo=gen._cosmo_fid,
        tracer_bin="LRG2", zrange=gen.cfg["zrange"], z_eff=z, area=cs._tracer_area("LRG2"),
        apmode=gen.apmode, lean=True)
    P = dict(info["params"])
    truth = {**P, "qpar": 1.02, "qper": 0.985}
    native = cs._native_xi_theory("LRG2", gen.bundle, info["template"])
    data = cs._xi_predictor(native, gen.bundle)(truth)
    cov = gen.grieb_cov(info, N_tracers=N, extra_params={"qpar": 1.02, "qper": 0.985})
    best, chi2 = cs.fit_fixed_template("LRG2", gen.apmode, gen.bundle, info["template"], data, cov,
                                       start={**P, "qpar": 1.0, "qper": 1.0}, prior_centre=P)
    assert best["qpar"] == pytest.approx(1.02, abs=1e-6)
    assert best["qper"] == pytest.approx(0.985, abs=1e-6)
    assert chi2 == pytest.approx(0.0, abs=1e-8)


@needs_bundles
def test_worker_returns_fit_diagnostics_off_fiducial():
    from tracer_forecast_emulator.bao import generate_covar_data as g
    args = g._build_arg_parser().parse_args(
        ["--space", "config", "--tracer-bin", "LRG2", "--cosmo-model", "base", "--fixed-template"])
    worker, make_task = g._backend(args, *g._task_inputs(args))
    sample, targets, tb, diag = worker(make_task({"N_tracers": 2.0e6, "Om": 0.25, "hrdrag": 99.0}))
    assert tb is None, tb
    assert set(diag) == {"fit_chi2_min", "fit_alpha_bias_par", "fit_alpha_bias_per"}
    assert diag["fit_chi2_min"] > 0.0
    assert all(np.isfinite(v) for v in diag.values())


def test_save_dataset_splits_extras_with_rows(tmp_path):
    from tracer_forecast_emulator import util
    from sklearn.model_selection import train_test_split
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 3)); y = rng.normal(size=(50, 2))
    tag = np.arange(50, dtype=float)
    util.save_dataset(str(tmp_path), ["a", "b", "c"], X, y, target_names=["t0", "t1"],
                      name="T", version=1, extras={"fit_tag": tag})
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=1)
    for split, Xs, ys in (("train", Xtr, ytr), ("test", Xte, yte)):
        d = np.load(tmp_path / "v1" / f"T_{split}.npz")
        np.testing.assert_array_equal(d["x"], Xs)
        np.testing.assert_array_equal(d["y"], ys)
        np.testing.assert_array_equal(X[d["fit_tag"].astype(int)], d["x"])


def test_alpha_box_posterior_limits():
    from tracer_forecast_emulator.bao import config_space as cs
    box_sd = 0.4 / np.sqrt(12.0)
    # 1D: exact truncated normal; tiny sigma untouched, no information -> box.
    m, c, _ = cs.alpha_box_posterior("qiso", [1.0], np.array([[1 / 0.01 ** 2]]))
    assert np.sqrt(c[0, 0]) == pytest.approx(0.01, rel=1e-9)
    m, c, _ = cs.alpha_box_posterior("qiso", [1.0], np.array([[1e-30]]))
    assert np.sqrt(c[0, 0]) == pytest.approx(box_sd, rel=1e-9)
    # 2D: detected -> the Fisher's covariance to the prior Jacobian (~1e-4).
    C = np.array([[0.02 ** 2, -0.4 * 0.02 * 0.012], [-0.4 * 0.02 * 0.012, 0.012 ** 2]])
    m, c, sd_iso = cs.alpha_box_posterior("qparqper", [1.0, 1.0], np.linalg.inv(C))
    np.testing.assert_allclose(np.sqrt(np.diag(c)), np.sqrt(np.diag(C)), rtol=5e-4)
    # 2D: no information (or a non-finite Fisher) -> α_iso spread is the box's.
    for F in (np.eye(2) * 1e-30, np.full((2, 2), np.nan)):
        m, c, sd_iso = cs.alpha_box_posterior("qparqper", [1.0, 1.0], F)
        assert sd_iso == pytest.approx(box_sd, rel=1e-3)
        assert np.all(np.isfinite(c)) and np.all(np.sqrt(np.diag(c)) < 0.2)


@needs_bundles
def test_no_detection_is_bounded_by_the_alpha_box():
    """LRG2 at Ω_m = 0.8: the Fisher alone gave σ(D_H/r_d) ~ 1e11."""
    from tracer_forecast_emulator.bao import config_space as cs
    r = cs.xi_sigma_generator("LRG2").sigma_triplet(Om=0.8, fixed_template=True)
    for k in ("DH", "DM", "DV"):
        frac = r[f"{k}_over_rs"] / r[f"{k}_over_rd_fid"]
        assert 0.05 < frac < 0.2, (k, frac)


def test_label_default_is_template_at_theta():
    from tracer_forecast_emulator.bao import generate_covar_data as g
    args = g._build_arg_parser().parse_args(["--space", "config", "--tracer-bin", "LRG2"])
    assert args.fixed_template is False


@pytest.mark.slow
@pytest.mark.parametrize("tracer", ["LRG2", "QSO"])
def test_fourier_fixed_template_equals_labels_at_fiducial(tracer):
    """Also guards the pipeline-root trap: evaluating the observable or the
    covariance theory directly after the likelihood exists drops the broadband
    pinning and inflates σ 1.5-2x."""
    from tracer_forecast_emulator import util
    from tracer_forecast_emulator.bao import generate_covar_data as g
    if not util.thecov_kernel_path(tracer, 1.0, 0.01, "bao", 0.30).exists():
        pytest.skip(f"no BAO thecov kernel for {tracer}")
    sample = {"N_tracers": float(util.ntracers(tracer, "dr1")), "Om": 0.3152, "hrdrag": 99.0}
    args = g._build_arg_parser().parse_args(
        ["--space", "fourier", "--tracer-bin", tracer, "--cosmo-model", "base"])
    worker, make_task = g._backend(args, *g._task_inputs(args))
    label_task = make_task(sample)
    # The fixed-template fit is built in theta's coordinates (fixed_template,
    # coords at positions 10 and 11); at the fiducial q' = 1, so they agree.
    fixed_task = (*label_task[:10], True, "theta")
    out = []
    for task in (label_task, fixed_task):
        res = worker(task)
        assert res[2] is None, res[2]
        out.append(np.asarray(res[1]))
    np.testing.assert_allclose(out[1], out[0], rtol=1e-3, atol=1e-3)
