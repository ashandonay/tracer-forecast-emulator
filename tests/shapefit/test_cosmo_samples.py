"""The ShapeFit covar generator draws its cosmologies from a prior-sample file
(`--cosmo-samples`, bao's `core.InputSampler`), e.g. bedcosmo's tempered DR1
ShapeFit prior chain."""
import json
import sys

import numpy as np
import pytest

from tracer_forecast_emulator.bao import core as bao_core
from tracer_forecast_emulator.shapefit import core as sf_core
from tracer_forecast_emulator.shapefit import generate_covar_data as gcd

BASE = sf_core.COSMO_MODELS["base"]


def _samples_file(tmp_path, n=300, seed=0):
    rng = np.random.default_rng(seed)
    fid = np.array([sf_core.FIDUCIAL_SAMPLE[p] for p in BASE])
    s = fid * (1.0 + 0.02 * rng.standard_normal((n, len(BASE))))
    path = tmp_path / "base_T16.npz"
    np.savez(path, samples=s, metadata=json.dumps({"param_names": BASE, "temperature": 16.0}))
    return path, s


def test_normal_priors_get_a_sigma_clip_uniform_box(tmp_path):
    """omega_b and n_s are normal priors; their uniform rows span +-sigma_clip sd."""
    path, _ = _samples_file(tmp_path)
    priors = {"N_tracers": {"dist": "uniform", "low": 1e5, "high": 2e5},
              **{p: dict(sf_core.DEFAULT_PRIORS[p]) for p in BASE}}
    src = bao_core.InputSampler(priors, seed=0, sigma_clip=3.0, samples_path=path,
                                uniform_fraction=0.5)
    box = src.provenance["bounding_box"]
    for p in ("omega_b", "n_s"):
        mu, sd = priors[p]["mu"], priors[p]["sigma"]
        assert box[p] == pytest.approx([mu - 3.0 * sd, mu + 3.0 * sd])
    for p in ("omega_cdm", "h", "ln10A_s"):
        assert box[p] == [priors[p]["low"], priors[p]["high"]]
    uni = [r for r in src.draw(200) if r["from_samples"] == 0.0]
    assert uni and all(box[p][0] <= r[p] <= box[p][1] for r in uni for p in BASE)


def _stub_worker(task):
    sample = task[0]
    try:
        sf_core._check_omega_m(sample["omega_cdm"], sample["omega_b"], sample["h"])
    except ValueError as exc:
        return None, None, str(exc)
    return sample, [sample["h"]] * len(sf_core.TARGET_NAMES), None


def test_generator_draws_from_the_samples_file(tmp_path, monkeypatch):
    path, s = _samples_file(tmp_path)
    monkeypatch.setattr(gcd, "_backend",
                        lambda args, *a: (_stub_worker, lambda smp: (smp,)))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "generate_covar_data.py", "--tracer-bin", "LRG2", "--n-samples", "40",
        "--save-path", str(out), "--version", "1", "--cosmo-samples", str(path),
        "--cosmo-uniform-fraction", "0.25", "--seed", "2"])
    gcd.main()

    vdir = out / "v1"
    meta = json.loads((vdir / "LRG2_meta.json").read_text())
    assert meta["cosmo_samples"]["path"] == str(path.resolve())
    assert meta["cosmo_samples"]["uniform_fraction"] == 0.25

    with np.load(vdir / "LRG2_train.npz") as tr, np.load(vdir / "LRG2_test.npz") as te:
        names = [str(n) for n in tr["param_names"]]
        X = np.concatenate([tr["x"], te["x"]])
        flags = np.concatenate([tr["from_cosmo_samples"], te["from_cosmo_samples"]])
    assert len(X) == 40
    cols = [names.index(p) for p in BASE]
    file_rows = {tuple(np.round(r, 12)) for r in s}
    from_file = [tuple(np.round(X[i, cols], 12)) in file_rows for i in range(len(X))]
    assert np.array_equal(np.array(from_file), flags == 1.0)
    assert 0 < (flags == 0.0).sum() < 40
    nt = X[:, names.index("N_tracers")]
    lo, hi = gcd.ntracers_range("LRG2", "dr1")
    assert ((nt >= lo) & (nt <= hi)).all()


def _stub_mean_worker(task):
    sample = task[0]
    try:
        sf_core._check_omega_m(sample["omega_cdm"], sample["omega_b"], sample["h"])
    except ValueError as exc:
        return None, None, str(exc)
    return sample, [sample["h"]] * len(sf_core.MEAN_TARGET_NAMES), None


def test_mean_generator_draws_from_the_samples_file(tmp_path, monkeypatch):
    from tracer_forecast_emulator.shapefit import fourier_space
    from tracer_forecast_emulator.shapefit import generate_mean_data as gmd

    path, s = _samples_file(tmp_path)
    monkeypatch.setattr(fourier_space, "_worker_run_mean_targets", _stub_mean_worker)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", [
        "generate_mean_data.py", "--tracer-bin", "LRG2", "--n-samples", "40",
        "--save-path", str(out), "--version", "1", "--cosmo-samples", str(path),
        "--cosmo-uniform-fraction", "0.25", "--seed", "2"])
    gmd.main()

    vdir = out / "v1"
    meta = json.loads((vdir / "LRG2_meta.json").read_text())
    assert meta["cosmo_samples"]["path"] == str(path.resolve())
    with np.load(vdir / "LRG2_train.npz") as tr, np.load(vdir / "LRG2_test.npz") as te:
        names = [str(n) for n in tr["param_names"]]
        X = np.concatenate([tr["x"], te["x"]])
        flags = np.concatenate([tr["from_cosmo_samples"], te["from_cosmo_samples"]])
    assert len(X) == 40
    cols = [names.index(p) for p in BASE]
    file_rows = {tuple(np.round(r, 12)) for r in s}
    from_file = [tuple(np.round(X[i, cols], 12)) in file_rows for i in range(len(X))]
    assert np.array_equal(np.array(from_file), flags == 1.0)
    assert 0 < (flags == 0.0).sum() < 40
