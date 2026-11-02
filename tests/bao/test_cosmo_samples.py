"""`--cosmo-samples`: cosmology rows drawn from a file of prior samples (e.g.
bedcosmo's tempered DR1 prior chain) instead of the box, N_tracers still from
its box (`core.CosmoSampleSource`)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
# Repo root only, for `import util` (see test_fourier_eval_windowed.py).
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tracer_forecast_emulator.bao import core  # noqa: E402
import util  # noqa: E402


def _samples_file(tmp_path, names=("Om", "hrdrag"), n=500, seed=0):
    rng = np.random.default_rng(seed)
    s = np.column_stack([rng.uniform(0.2, 0.4, n), rng.uniform(90.0, 110.0, n)])
    path = tmp_path / "prior.npz"
    np.savez(path, samples=s, metadata=json.dumps({"param_names": list(names), "temperature": 16.0}))
    return path, s


def test_rows_come_from_the_file_without_repeats(tmp_path):
    path, s = _samples_file(tmp_path)
    src = core.CosmoSampleSource(path, ["Om", "hrdrag"], seed=3)
    rows = src.draw(200) + src.draw(300)
    got = np.array([[r["Om"], r["hrdrag"]] for r in rows])
    assert {tuple(x) for x in got} == {tuple(x) for x in s}  # every row, once
    assert all(r["from_samples"] == 1.0 for r in rows)
    with pytest.raises(RuntimeError, match="all 500 cosmology samples used"):
        src.draw(1)


def test_the_permutation_is_seeded(tmp_path):
    path, _ = _samples_file(tmp_path)
    a = core.CosmoSampleSource(path, ["Om", "hrdrag"], seed=1).draw(10)
    b = core.CosmoSampleSource(path, ["Om", "hrdrag"], seed=1).draw(10)
    c = core.CosmoSampleSource(path, ["Om", "hrdrag"], seed=2).draw(10)
    assert a == b and a != c


def test_columns_must_be_the_models_parameters(tmp_path):
    path, _ = _samples_file(tmp_path, names=("Om", "w0"))
    with pytest.raises(ValueError, match="the model varies"):
        core.CosmoSampleSource(path, ["Om", "hrdrag"], seed=0)


def test_uniform_part_stays_in_the_box_and_obeys_constraints(tmp_path):
    rng = np.random.default_rng(0)
    s = np.column_stack([rng.uniform(0.2, 0.4, 400), rng.uniform(-0.3, 0.3, 400),
                         rng.uniform(90.0, 110.0, 400)])
    path = tmp_path / "ok.npz"
    np.savez(path, samples=s, metadata=json.dumps({"param_names": ["Om", "Ok", "hrdrag"]}))
    cons = {"valid_densities": {"params": ["Om", "Ok"], "lower": 0.0, "upper": 0.45}}
    src = core.CosmoSampleSource(path, ["Om", "Ok", "hrdrag"], seed=0,
                                 uniform_fraction=0.5, constraints=cons)
    rows = src.draw(300)
    uni = [r for r in rows if r["from_samples"] == 0.0]
    assert 100 < len(uni) < 200
    for r in uni:
        for p, (lo, hi) in src.provenance["bounding_box"].items():
            assert lo <= r[p] <= hi
        assert 0.0 < r["Om"] + r["Ok"] < 0.45


def test_n_tracers_keeps_its_box(tmp_path):
    path, s = _samples_file(tmp_path)
    src = core.CosmoSampleSource(path, ["Om", "hrdrag"], seed=0)
    priors = {"N_tracers": {"dist": "uniform", "low": 1e5, "high": 2e5},
              **{k: dict(core.DEFAULT_PRIORS[k]) for k in ("Om", "hrdrag")}}
    rows = core._constrained_samples(priors, {}, n_samples=50, seed=0, cosmo_source=src)
    assert all(1e5 <= r["N_tracers"] <= 2e5 for r in rows)
    file_rows = {tuple(x) for x in s}
    assert all((r["Om"], r["hrdrag"]) in file_rows for r in rows)


def test_generate_dataset_records_the_source_per_row(tmp_path):
    """Rows the worker rejects consume samples but leave no row; the per-row
    flag stays aligned with X."""
    path, _ = _samples_file(tmp_path)
    src = core.CosmoSampleSource(path, ["Om", "hrdrag"], seed=0, uniform_fraction=0.3)
    priors = {"N_tracers": {"dist": "uniform", "low": 1e5, "high": 2e5},
              **{k: dict(core.DEFAULT_PRIORS[k]) for k in ("Om", "hrdrag")}}

    def worker(s):
        return (None, None, "rejected") if s["Om"] > 0.35 else (s, [s["Om"]], None)

    diag = {}
    names, X, y = core.generate_dataset(priors, n_samples=40, batch_size=16, constraints={},
                                        worker_fn=worker, make_task=lambda s: s,
                                        diagnostics=diag, cosmo_source=src)
    assert X.shape == (40, 3) and len(diag["from_cosmo_samples"]) == 40
    assert np.all(X[:, names.index("Om")] <= 0.35)
    assert np.array_equal(y[:, 0], X[:, names.index("Om")])


def test_save_dataset_writes_the_metadata(tmp_path):
    X, y = np.zeros((10, 2)), np.zeros((10, 1))
    out = util.save_dataset(str(tmp_path), ["Om", "hrdrag"], X, y, target_names=["sigma_DV_over_rd"],
                            name="LRG2", version=1,
                            metadata={"cosmo_samples": {"sha256": "abc"}})
    assert json.loads((Path(out) / "LRG2_meta.json").read_text()) == {"cosmo_samples": {"sha256": "abc"}}


def test_box_quantile_trims_the_uniform_box(tmp_path):
    path, s = _samples_file(tmp_path, n=2000)
    src = core.CosmoSampleSource(path, ["Om", "hrdrag"], seed=0, uniform_fraction=0.5,
                                 box_quantile=0.1)
    lo, hi = src.provenance["bounding_box"]["Om"]
    assert lo == pytest.approx(np.quantile(s[:, 0], 0.1)) and hi == pytest.approx(np.quantile(s[:, 0], 0.9))
    assert all(lo <= r["Om"] <= hi for r in src.draw(200) if r["from_samples"] == 0.0)
