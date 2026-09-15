"""bao/§127: config labels forecast the measurement DESI's pipeline makes of universe θ.

The analysis template and coordinate frame are DESI's fiducial, fitted to θ's data
vector; σ is the Fisher at that fit. Pinned here:

1. At the fiducial the fixed-template analysis IS the old template-at-θ one:
   same σ, χ²_min = 0, no α bias.
2. The fit is a fit: data made by the fiducial template itself at a shifted α is
   recovered exactly, at χ² = 0.
3. Off the fiducial the α bias and χ²_min come back per sample, and the worker
   hands them to the dataset as diagnostics.
4. `save_dataset` splits extras with the same rows as x/y, and x/y are split
   exactly as before extras existed.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_BUNDLE_DIR = Path.home() / "data" / "desi" / "bao_dr1" / "likelihoods"
needs_bundles = pytest.mark.skipif(
    not (_BUNDLE_DIR.is_dir() and any(_BUNDLE_DIR.glob("*.h5"))),
    reason="DESI DR1 correlation bundles not available")


@needs_bundles
@pytest.mark.parametrize("tracer", ["LRG2", "QSO"])
def test_fixed_template_equals_old_convention_at_fiducial(tracer):
    from desilike_emulator.bao import config_space as cs
    gen = cs.xi_sigma_generator(tracer)
    new = gen.sigma_triplet()
    old = gen.sigma_triplet(fixed_template=False)
    for k in ("DH_over_rs", "DM_over_rs", "DV_over_rs"):
        assert new[k] == pytest.approx(old[k], rel=1e-8), k
    if "rho_DH_DM" in old:
        assert new["rho_DH_DM"] == pytest.approx(old["rho_DH_DM"], abs=1e-8)
    assert new["chi2_min"] == pytest.approx(0.0, abs=1e-12)
    for k in ("alpha_bias_par", "alpha_bias_per", "alpha_bias_iso"):
        if k in new:
            assert abs(new[k]) < 1e-10, k


@needs_bundles
def test_fit_recovers_alpha_from_its_own_template():
    from desilike_emulator.bao import config_space as cs, core
    gen = cs.xi_sigma_generator("LRG2")
    N = gen._N_fid
    import util
    z = float(util.effective_redshift("LRG2", n_tracers=N))
    info = core.build_bao_likelihood(
        N_tracers=N, theta_cosmo=gen._theta_fid, hrdrag=gen._hrdrag_fid, cosmo=gen._cosmo_fid,
        tracer_bin="LRG2", zrange=gen.cfg["zrange"], z_eff=z, area=cs._tracer_area("LRG2"),
        apmode=gen.apmode, lean=True)
    P = dict(info["params"])
    truth = {**P, "qpar": 1.02, "qper": 0.985}
    native = cs._native_xi_theory("LRG2", gen.bundle, info["template"])
    data = cs._xi_predictor(native, gen.bundle)(truth)
    cov = gen.windowed_cov(info, N_tracers=N, extra_params={"qpar": 1.02, "qper": 0.985})
    best, chi2 = cs.fit_fixed_template("LRG2", gen.apmode, gen.bundle, info["template"], data, cov,
                                       start={**P, "qpar": 1.0, "qper": 1.0}, prior_centre=P)
    assert best["qpar"] == pytest.approx(1.02, abs=1e-6)
    assert best["qper"] == pytest.approx(0.985, abs=1e-6)
    assert chi2 == pytest.approx(0.0, abs=1e-8)


@needs_bundles
def test_worker_returns_fit_diagnostics_off_fiducial():
    from desilike_emulator.bao import generate_covar_data as g
    args = g._build_arg_parser().parse_args(
        ["--space", "config", "--tracer-bin", "LRG2", "--cosmo-model", "base"])
    worker, make_task = g._backend(args, *g._task_inputs(args))
    sample, targets, tb, diag = worker(make_task({"N_tracers": 2.0e6, "Om": 0.25, "hrdrag": 99.0}))
    assert tb is None, tb
    assert set(diag) == {"fit_chi2_min", "fit_alpha_bias_par", "fit_alpha_bias_per"}
    assert diag["fit_chi2_min"] > 0.0
    assert all(np.isfinite(v) for v in diag.values())


def test_save_dataset_splits_extras_with_rows(tmp_path):
    import util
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
