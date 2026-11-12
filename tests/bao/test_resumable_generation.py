"""`core.generate_dataset` with a partial file (`generation_checkpoint`): an
uninterrupted run returns what the in-memory loop always did, a run killed
partway and resumed returns the same dataset as an uninterrupted one, and a
resume under different arguments is refused."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tracer_forecast_emulator.bao import core  # noqa: E402
from tracer_forecast_emulator.bao.generation_checkpoint import (  # noqa: E402
    CheckpointMismatch,
    GenerationCheckpoint,
    finished_dataset,
    partial_path,
    run_config_from_args,
)
import util  # noqa: E402

N_PRIOR = {"dist": "uniform", "low": 1e5, "high": 2e5}


def _priors(*names):
    return {"N_tracers": dict(N_PRIOR), **{k: dict(core.DEFAULT_PRIORS[k]) for k in names}}


def flaky(s):
    """Deterministic in its input: rejects a slice of Om, returns a diagnostic."""
    if 0.3 < s["Om"] < 0.45:
        return None, None, "rejected"
    return s, [s["Om"] * 2.0, s["N_tracers"] * 1e-6], None, {"chi2": s["Om"] ** 2}


class Killed(Exception):
    pass


def _killed_after(n):
    calls = [0]

    def worker(s):
        calls[0] += 1
        if calls[0] > n:
            raise Killed
        return flaky(s)
    return worker


def _reference(priors, n_samples, worker, sampler):
    """The serial loop as it was before the partial file: draw the missing
    count, run every draw in order, repeat."""
    names = list(priors)
    X, Y, diag = [], [], {}
    while len(X) < n_samples:
        for s in sampler.draw(n_samples - len(X)):
            r = worker(s)
            if r[0] is None:
                continue
            X.append([r[0][p] for p in names])
            Y.append(r[1])
            for k, v in (r[3] if len(r) > 3 else {}).items():
                diag.setdefault(k, []).append(float(v))
            if "from_samples" in r[0]:
                diag.setdefault("from_cosmo_samples", []).append(r[0]["from_samples"])
    return names, np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64), diag


def _samples_file(tmp_path, n=2000):
    rng = np.random.default_rng(3)
    s = np.column_stack([rng.uniform(0.2, 0.4, n), rng.uniform(90.0, 110.0, n)])
    path = tmp_path / "prior.npz"
    np.savez(path, samples=s, metadata=json.dumps({"param_names": ["Om", "hrdrag"]}))
    return path


def _sampler(kind, pri, tmp_path, seed=7):
    if kind == "box":
        return core.InputSampler(pri, {}, seed=seed)
    return core.InputSampler(pri, seed=seed, samples_path=_samples_file(tmp_path),
                             uniform_fraction=0.3)


def _run(pri, n, worker, sampler, checkpoint=None, workers=1):
    diag = {}
    names, X, y = core.generate_dataset(pri, n_samples=n, constraints={}, worker_fn=worker,
                                        make_task=lambda s: s, diagnostics=diag,
                                        sampler=sampler, seed=7, checkpoint=checkpoint,
                                        workers=workers)
    return names, X, y, diag


@pytest.mark.parametrize("kind", ["box", "samples"])
def test_uninterrupted_run_is_unchanged(tmp_path, kind):
    """Same rows, same order, same diagnostics as the in-memory loop -- with and
    without a partial file -- and the partial file holds every attempt."""
    pri = _priors("Om", "hrdrag")
    ref = _reference(pri, 150, flaky, _sampler(kind, pri, tmp_path))
    assert len(ref[1]) == 150 and len(ref[3]["chi2"]) == 150

    plain = _run(pri, 150, flaky, _sampler(kind, pri, tmp_path))
    ck = GenerationCheckpoint(tmp_path / "p.npz", {"a": 1}, every=7)
    saved = _run(pri, 150, flaky, _sampler(kind, pri, tmp_path), checkpoint=ck)
    for got in (plain, saved):
        assert got[0] == ref[0]
        assert np.array_equal(got[1], ref[1]) and np.array_equal(got[2], ref[2])
        assert got[3] == ref[3]
    with np.load(ck.path) as z:
        assert z["done_ok"].sum() == 150 and len(z["done_ok"]) > 150   # failures recorded
        assert len(z["rounds"]) > 1


@pytest.mark.parametrize("kind", ["box", "samples"])
@pytest.mark.parametrize("kill_at", [5, 150, 165])   # first round, its end, a later round
def test_killed_then_resumed_equals_uninterrupted(tmp_path, kind, kill_at):
    pri = _priors("Om", "hrdrag")
    full = _run(pri, 150, flaky, _sampler(kind, pri, tmp_path))

    path = tmp_path / "p.npz"
    with pytest.raises(Killed):
        _run(pri, 150, _killed_after(kill_at), _sampler(kind, pri, tmp_path),
             checkpoint=GenerationCheckpoint(path, {"a": 1}, every=50))
    with np.load(path) as z:
        assert len(z["done_ok"]) == kill_at          # saved on the way out, not just every 50

    seen = []

    def counting(s):
        seen.append(s)
        return flaky(s)

    resumed = _run(pri, 150, counting, _sampler(kind, pri, tmp_path),
                   checkpoint=GenerationCheckpoint(path, {"a": 1}, resume=True))
    with np.load(path) as z:
        assert len(seen) + kill_at == len(z["done_ok"])   # nothing run twice
    assert resumed[0] == full[0]
    assert np.array_equal(resumed[1], full[1]) and np.array_equal(resumed[2], full[2])
    assert resumed[3] == full[3]


def test_resumed_dataset_files_are_byte_identical(tmp_path):
    """Through save_dataset: same train/test split, same bytes."""
    pri = _priors("Om", "hrdrag")
    full = _run(pri, 120, flaky, _sampler("box", pri, tmp_path))
    path = tmp_path / "p.npz"
    with pytest.raises(Killed):
        _run(pri, 120, _killed_after(60), _sampler("box", pri, tmp_path),
             checkpoint=GenerationCheckpoint(path, every=10))
    resumed = _run(pri, 120, flaky, _sampler("box", pri, tmp_path),
                   checkpoint=GenerationCheckpoint(path, resume=True))
    outs = []
    for tag, (names, X, y, diag) in (("a", full), ("b", resumed)):
        outs.append(Path(util.save_dataset(str(tmp_path / tag), names, X, y,
                                           target_names=["t0", "t1"], name="LRG2",
                                           extras=diag)))
    for split in ("train", "test"):
        assert (outs[0] / f"LRG2_{split}.npz").read_bytes() == \
               (outs[1] / f"LRG2_{split}.npz").read_bytes()


def test_existing_partial_needs_resume(tmp_path):
    pri = _priors("Om", "hrdrag")
    path = tmp_path / "p.npz"
    _run(pri, 20, flaky, _sampler("box", pri, tmp_path), checkpoint=GenerationCheckpoint(path))
    with pytest.raises(FileExistsError, match="--resume"):
        GenerationCheckpoint(path)


@pytest.mark.parametrize("change", ["n_samples", "seed", "run_config", "priors"])
def test_resume_refuses_a_different_run(tmp_path, change):
    pri = _priors("Om", "hrdrag")
    path = tmp_path / "p.npz"
    with pytest.raises(Killed):
        _run(pri, 50, _killed_after(20), _sampler("box", pri, tmp_path),
             checkpoint=GenerationCheckpoint(path, {"windowed": True}))
    before = path.read_bytes()
    n, seed, cfg, pri2 = 50, 7, {"windowed": True}, pri
    if change == "n_samples":
        n = 60
    elif change == "seed":
        seed = 8
    elif change == "run_config":
        cfg = {"windowed": False}
    else:
        pri2 = _priors("Om", "hrdrag")
        pri2["Om"]["high"] = 0.45
    ck = GenerationCheckpoint(path, cfg, resume=True)
    with pytest.raises(CheckpointMismatch, match="windowed|n_samples|seed|priors"):
        core.generate_dataset(pri2, n_samples=n, constraints={}, worker_fn=flaky,
                              make_task=lambda s: s, seed=seed,
                              sampler=core.InputSampler(pri2, {}, seed=seed), checkpoint=ck)
    assert path.read_bytes() == before          # a refused resume leaves the file alone


def test_resume_refuses_draws_it_cannot_reproduce(tmp_path):
    """The sampler is replayed and checked against the stored inputs."""
    pri = _priors("Om", "hrdrag")
    path = tmp_path / "p.npz"
    with pytest.raises(Killed):
        _run(pri, 50, _killed_after(20), _sampler("box", pri, tmp_path),
             checkpoint=GenerationCheckpoint(path))

    class Shifted(core.InputSampler):
        def draw(self, n):
            return [{**s, "Om": s["Om"] + 1e-12} for s in super().draw(n)]

    with pytest.raises(RuntimeError, match="no longer reproduces"):
        _run(pri, 50, flaky, Shifted(pri, {}, seed=7),
             checkpoint=GenerationCheckpoint(path, resume=True))


def test_cli_arguments():
    """--resume / --checkpoint-every exist in both generators and only the
    operational arguments are left out of the resume check."""
    from tracer_forecast_emulator.bao import generate_covar_data as bao_gen
    args = bao_gen._build_arg_parser().parse_args(["--resume", "--workers", "8"])
    assert args.resume and args.checkpoint_every == 200
    cfg = run_config_from_args(args)
    assert {"workers", "maxtasksperchild", "resume", "checkpoint_every"}.isdisjoint(cfg)
    assert {"seed", "n_samples", "windowed", "coords", "version", "cosmo_samples"} <= set(cfg)
    assert partial_path("/x/y", "LRG2") == Path("/x/y/LRG2_partial.npz")


def test_finished_dataset(tmp_path):
    """A resumed driver run skips a tracer whose splits are already saved."""
    assert finished_dataset(tmp_path, None, "LRG2") is None
    assert finished_dataset(tmp_path, 3, "LRG2") is None
    (tmp_path / "v3").mkdir()
    (tmp_path / "v3" / "LRG2_train.npz").write_bytes(b"")
    assert finished_dataset(tmp_path, 3, "LRG2") == tmp_path / "v3"
    assert finished_dataset(tmp_path, 3, "ELG2") is None


def test_shapefit_cli_has_resume():
    sf_gen = pytest.importorskip("tracer_forecast_emulator.shapefit.generate_covar_data")
    args = sf_gen._build_arg_parser().parse_args(["--resume"])
    assert args.resume and args.checkpoint_every == 200


_STUB = """
def flaky(s):
    if 0.3 < s["Om"] < 0.45:
        return None, None, "rejected"
    return s, [s["Om"] * 2.0, s["N_tracers"] * 1e-6], None, {"chi2": s["Om"] ** 2}
"""


@pytest.mark.slow
def test_parallel_pool_returns_draw_order(tmp_path, monkeypatch):
    """The pool finishes rows in any order; the dataset comes back in draw
    order, identical to the serial run, and resumes the same way. The worker
    lives in a module of its own on sys.path, which the spawn children inherit,
    because they cannot import a pytest test module by its pytest name."""
    (tmp_path / "resume_stub_worker.py").write_text(_STUB)
    monkeypatch.syspath_prepend(str(tmp_path))
    import resume_stub_worker
    pri = _priors("Om", "hrdrag")
    serial = _run(pri, 40, flaky, _sampler("box", pri, tmp_path))
    par = _run(pri, 40, resume_stub_worker.flaky, _sampler("box", pri, tmp_path), workers=2)
    assert np.array_equal(serial[1], par[1]) and np.array_equal(serial[2], par[2])
    assert serial[3] == par[3]

    path = tmp_path / "p.npz"
    with pytest.raises(Killed):
        _run(pri, 40, _killed_after(25), _sampler("box", pri, tmp_path),
             checkpoint=GenerationCheckpoint(path))
    resumed = _run(pri, 40, resume_stub_worker.flaky, _sampler("box", pri, tmp_path),
                   checkpoint=GenerationCheckpoint(path, resume=True), workers=2)
    assert np.array_equal(serial[1], resumed[1]) and np.array_equal(serial[2], resumed[2])
    assert serial[3] == resumed[3]
