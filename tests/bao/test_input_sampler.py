"""`core.InputSampler`: the generator's inputs from the prior box (Latin
hypercube) or from a file of prior samples (`--cosmo-samples`, e.g. bedcosmo's
tempered DR1 prior chain), N_tracers by Latin hypercube in both, and
`generate_dataset` keeping each batch's stratification."""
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

N_PRIOR = {"dist": "uniform", "low": 1e5, "high": 2e5}


def _priors(*names):
    return {"N_tracers": dict(N_PRIOR), **{k: dict(core.DEFAULT_PRIORS[k]) for k in names}}


def _samples_file(tmp_path, names=("Om", "hrdrag"), n=500, seed=0):
    rng = np.random.default_rng(seed)
    s = np.column_stack([rng.uniform(0.2, 0.4, n), rng.uniform(90.0, 110.0, n)])
    path = tmp_path / "prior.npz"
    np.savez(path, samples=s, metadata=json.dumps({"param_names": list(names), "temperature": 16.0}))
    return path, s


def _strata(values, low, high):
    """Which of len(values) equal strata of [low, high) each value falls in."""
    return np.floor((np.asarray(values) - low) / (high - low) * len(values)).astype(int)


def _is_lhs(values, low=N_PRIOR["low"], high=N_PRIOR["high"]):
    return sorted(_strata(values, low, high)) == list(range(len(values)))


def test_rows_come_from_the_file_without_repeats(tmp_path):
    path, s = _samples_file(tmp_path)
    src = core.InputSampler(_priors("Om", "hrdrag"), samples_path=path, seed=3)
    rows = src.draw(200) + src.draw(300)
    got = np.array([[r["Om"], r["hrdrag"]] for r in rows])
    assert {tuple(x) for x in got} == {tuple(x) for x in s}  # every row, once
    assert all(r["from_samples"] == 1.0 for r in rows)
    with pytest.raises(RuntimeError, match="all 500 cosmology samples used"):
        src.draw(1)


def test_the_permutation_is_seeded(tmp_path):
    path, _ = _samples_file(tmp_path)
    pri = _priors("Om", "hrdrag")
    a = core.InputSampler(pri, samples_path=path, seed=1).draw(10)
    b = core.InputSampler(pri, samples_path=path, seed=1).draw(10)
    c = core.InputSampler(pri, samples_path=path, seed=2).draw(10)
    assert a == b and a != c


def test_columns_must_be_the_models_parameters(tmp_path):
    path, _ = _samples_file(tmp_path, names=("Om", "w0"))
    with pytest.raises(ValueError, match="the model varies"):
        core.InputSampler(_priors("Om", "hrdrag"), samples_path=path, seed=0)


def test_uniform_options_need_a_samples_file():
    with pytest.raises(ValueError, match="need samples_path"):
        core.InputSampler(_priors("Om", "hrdrag"), uniform_fraction=0.2)


def test_uniform_part_stays_in_the_box_and_obeys_constraints(tmp_path):
    rng = np.random.default_rng(0)
    s = np.column_stack([rng.uniform(0.2, 0.4, 400), rng.uniform(-0.3, 0.3, 400),
                         rng.uniform(90.0, 110.0, 400)])
    path = tmp_path / "ok.npz"
    np.savez(path, samples=s, metadata=json.dumps({"param_names": ["Om", "Ok", "hrdrag"]}))
    cons = {"valid_densities": {"params": ["Om", "Ok"], "lower": 0.0, "upper": 0.45}}
    src = core.InputSampler(_priors("Om", "Ok", "hrdrag"), cons, seed=0, samples_path=path,
                            uniform_fraction=0.5)
    rows = src.draw(300)
    uni = [r for r in rows if r["from_samples"] == 0.0]
    assert 100 < len(uni) < 200
    for r in uni:
        for p, (lo, hi) in src.provenance["bounding_box"].items():
            assert lo <= r[p] <= hi
        assert 0.0 < r["Om"] + r["Ok"] < 0.45


def test_box_quantile_trims_the_uniform_box(tmp_path):
    path, s = _samples_file(tmp_path, n=2000)
    src = core.InputSampler(_priors("Om", "hrdrag"), samples_path=path, seed=0,
                            uniform_fraction=0.5, uniform_box="samples", box_quantile=0.1)
    lo, hi = src.provenance["bounding_box"]["Om"]
    assert lo == pytest.approx(np.quantile(s[:, 0], 0.1)) and hi == pytest.approx(np.quantile(s[:, 0], 0.9))
    assert all(lo <= r["Om"] <= hi for r in src.draw(200) if r["from_samples"] == 0.0)


def test_uniform_box_defaults_to_the_prior_box(tmp_path):
    """The samples span Om 0.2-0.4; the uniform rows must cover the prior's
    0.01-0.99, the support the samples' prior can draw from."""
    path, _ = _samples_file(tmp_path, n=2000)
    pri = _priors("Om", "hrdrag")
    src = core.InputSampler(pri, samples_path=path, seed=0, uniform_fraction=0.5)
    assert src.provenance["uniform_box"] == "prior"
    for p in ("Om", "hrdrag"):
        assert src.provenance["bounding_box"][p] == [pri[p]["low"], pri[p]["high"]]
    om = [r["Om"] for r in src.draw(400) if r["from_samples"] == 0.0]
    assert min(om) < 0.2 and max(om) > 0.4


def test_box_quantile_needs_the_samples_box(tmp_path):
    path, _ = _samples_file(tmp_path)
    with pytest.raises(ValueError, match="uniform_box='samples'"):
        core.InputSampler(_priors("Om", "hrdrag"), samples_path=path, seed=0,
                          uniform_fraction=0.2, box_quantile=0.1)


def test_each_batch_is_a_latin_hypercube_in_n_tracers(tmp_path):
    path, _ = _samples_file(tmp_path, n=2000)
    for src in (core.InputSampler(_priors("Om", "hrdrag"), seed=0),
                core.InputSampler(_priors("Om", "hrdrag"), samples_path=path, seed=0)):
        for n in (37, 400):
            assert _is_lhs([r["N_tracers"] for r in src.draw(n)])


def test_the_box_stratifies_free_parameters_and_constrains_pairs():
    pri = _priors("Om", "Ok", "hrdrag")
    cons = {"valid_densities": {"params": ["Om", "Ok"], "lower": 0.0, "upper": 1.0}}
    rows = core.InputSampler(pri, cons, seed=4).draw(500)
    for p in ("N_tracers", "hrdrag"):
        lo, hi = pri[p]["low"], pri[p]["high"]
        assert _is_lhs([r[p] for r in rows], lo, hi)
    assert all(0.0 < r["Om"] + r["Ok"] < 1.0 for r in rows)


class _CountingSampler(core.InputSampler):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.sizes = []

    def draw(self, n):
        self.sizes.append(n)
        return super().draw(n)


def test_generate_dataset_keeps_the_stratification():
    """Every row of a batch is run, so with no failures the dataset IS the first
    batch's hypercube; failures are replaced by batches of exactly their count."""
    pri = _priors("Om", "hrdrag")

    def ok(s):
        return s, [s["Om"]], None

    sampler = _CountingSampler(pri, {}, seed=0)
    names, X, _ = core.generate_dataset(pri, n_samples=300, constraints={}, worker_fn=ok,
                                        make_task=lambda s: s, sampler=sampler)
    assert sampler.sizes == [300]
    assert _is_lhs(X[:, names.index("N_tracers")])

    fails = []

    def flaky(s):
        if s["Om"] > 0.4:
            fails.append(s)
            return None, None, "rejected"
        return s, [s["Om"]], None

    sampler = _CountingSampler(pri, {}, seed=0)
    names, X, _ = core.generate_dataset(pri, n_samples=300, constraints={}, worker_fn=flaky,
                                        make_task=lambda s: s, sampler=sampler)
    assert len(X) == 300 and sampler.sizes[0] == 300 and fails
    assert sum(sampler.sizes) == 300 + len(fails)   # each failure replaced, nothing spare


def test_generate_dataset_records_the_source_per_row(tmp_path):
    """Rows the worker rejects consume samples but leave no row; the per-row
    flag stays aligned with X."""
    path, _ = _samples_file(tmp_path)
    pri = _priors("Om", "hrdrag")
    src = core.InputSampler(pri, seed=0, samples_path=path, uniform_fraction=0.3)

    def worker(s):
        return (None, None, "rejected") if s["Om"] > 0.35 else (s, [s["Om"]], None)

    diag = {}
    names, X, y = core.generate_dataset(pri, n_samples=40, constraints={}, worker_fn=worker,
                                        make_task=lambda s: s, diagnostics=diag, sampler=src)
    assert X.shape == (40, 3) and len(diag["from_cosmo_samples"]) == 40
    assert np.all(X[:, names.index("Om")] <= 0.35)
    assert np.array_equal(y[:, 0], X[:, names.index("Om")])


def test_generate_dataset_refuses_a_sampler_for_other_priors():
    with pytest.raises(ValueError, match="sampler draws"):
        core.generate_dataset(_priors("Om", "hrdrag"), n_samples=1, constraints={},
                              worker_fn=lambda s: (s, [0.0], None), make_task=lambda s: s,
                              sampler=core.InputSampler(_priors("Om"), seed=0))


def test_save_dataset_writes_the_metadata(tmp_path):
    X, y = np.zeros((10, 2)), np.zeros((10, 1))
    out = util.save_dataset(str(tmp_path), ["Om", "hrdrag"], X, y, target_names=["sigma_DV_over_rd"],
                            name="LRG2", version=1,
                            metadata={"cosmo_samples": {"sha256": "abc"}})
    assert json.loads((Path(out) / "LRG2_meta.json").read_text()) == {"cosmo_samples": {"sha256": "abc"}}


LOG_N_PRIOR = {"dist": "loguniform", "low": 1e3, "high": 1e7}


def test_loguniform_n_tracers_is_a_latin_hypercube_in_log_n(tmp_path):
    """Each batch stratifies log N: one row per equal slice of [log low, log high),
    so every decade of the box gets the same share of rows."""
    path, _ = _samples_file(tmp_path, n=2000)
    pri = {**_priors("Om", "hrdrag"), "N_tracers": dict(LOG_N_PRIOR)}
    lo, hi = np.log(LOG_N_PRIOR["low"]), np.log(LOG_N_PRIOR["high"])
    for src in (core.InputSampler(pri, seed=0), core.InputSampler(pri, samples_path=path, seed=0)):
        for n in (37, 400):
            n_val = np.array([r["N_tracers"] for r in src.draw(n)])
            assert ((n_val >= LOG_N_PRIOR["low"]) & (n_val < LOG_N_PRIOR["high"])).all()
            assert sorted(_strata(np.log(n_val), lo, hi)) == list(range(n))
            per_decade = np.histogram(np.log10(n_val), bins=np.arange(3, 8))[0]
            assert per_decade.max() - per_decade.min() <= 1


def test_parse_priors_accepts_loguniform_and_rejects_nonpositive_bounds():
    assert util.parse_priors(json.dumps({"N_tracers": LOG_N_PRIOR}))["N_tracers"] == LOG_N_PRIOR
    for bad in ({"low": 0.0, "high": 1e7}, {"low": -1.0, "high": 1e7}, {"low": 1e7, "high": 1e3}):
        with pytest.raises(ValueError, match="0 < low < high"):
            util.parse_priors(json.dumps({"N_tracers": {"dist": "loguniform", **bad}}))


def test_generator_flag_sets_the_n_tracers_dist():
    from tracer_forecast_emulator.bao import generate_covar_data as gcd
    parser = gcd._build_arg_parser()
    assert parser.parse_args([]).ntracers_dist == "uniform"
    assert parser.parse_args(["--ntracers-dist", "loguniform"]).ntracers_dist == "loguniform"
    with pytest.raises(SystemExit):
        parser.parse_args(["--ntracers-dist", "normal"])
