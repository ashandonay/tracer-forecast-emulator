"""Log-transformed emulator inputs: train and every consumer must agree.

`train.py --log-inputs N_tracers` standardizes log N instead of N, and records
the list in the checkpoint as `log_inputs`. Any consumer that standardizes
inputs itself, with `(x - x_mu) / x_sigma`, would feed such a net linear N and
get confident garbage with no error. So consumers go through
`util.standardize_emulator_inputs`, and these tests pin that it reproduces
exactly what training fed the net. They also pin that checkpoints without the
key keep linear inputs, and that the torch path keeps gradients finite.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import util  # noqa: E402

torch = pytest.importorskip("torch")
train = pytest.importorskip("train")

PARAMS = ["N_tracers", "Om", "hrdrag"]
TARGETS = ["sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM"]


def _data(seed=0, n=200):
    rng = np.random.default_rng(seed)
    x = np.column_stack([
        10 ** rng.uniform(3, 7, n),       # N_tracers over four decades
        rng.uniform(0.1, 0.9, n),
        rng.uniform(80, 120, n),
    ]).astype(np.float32)
    y = np.column_stack([
        rng.uniform(0.1, 2, n), rng.uniform(0.1, 2, n), rng.uniform(-0.5, 0.5, n),
    ]).astype(np.float32)
    return x, y


def _ckpt(stats):
    return {
        "param_names": PARAMS,
        "x_mu": torch.from_numpy(stats["x_mu"]),
        "x_sigma": torch.from_numpy(stats["x_sigma"]),
        "log_inputs": stats["log_inputs"],
    }


def _standardize(log_inputs):
    x_tr, y_tr = _data(0)
    x_te, y_te = _data(1, 50)
    _, _, x_te_n, _, stats = train.standardize(
        x_tr, y_tr, x_te, y_te, TARGETS,
        param_names=PARAMS, log_inputs=log_inputs,
    )
    return x_tr, x_te, x_te_n, stats


def test_train_standardizes_log_n():
    x_tr, _, _, stats = _standardize(["N_tracers"])
    assert stats["log_inputs"] == ["N_tracers"]
    logn = np.log(x_tr[:, 0].astype(np.float64))
    np.testing.assert_allclose(stats["x_mu"][0, 0], logn.mean(), rtol=1e-5)
    # Om and hrdrag stay linear.
    np.testing.assert_allclose(stats["x_mu"][0, 1:], x_tr[:, 1:].mean(axis=0), rtol=1e-5)


@pytest.mark.parametrize("log_inputs", [[], ["N_tracers"]])
def test_consumer_reproduces_training_inputs(log_inputs):
    _, x_te, x_te_n, stats = _standardize(log_inputs)
    ckpt = _ckpt(stats)
    got = util.standardize_emulator_inputs(x_te, ckpt)
    np.testing.assert_allclose(got, x_te_n, rtol=1e-5, atol=1e-6)
    got_t = util.standardize_emulator_inputs(torch.from_numpy(x_te), ckpt)
    np.testing.assert_allclose(got_t.numpy(), x_te_n, rtol=1e-5, atol=1e-6)


def test_checkpoint_without_key_is_linear():
    _, x_te, x_te_n, stats = _standardize([])
    ckpt = _ckpt(stats)
    del ckpt["log_inputs"]
    np.testing.assert_allclose(util.standardize_emulator_inputs(x_te, ckpt), x_te_n,
                               rtol=1e-5, atol=1e-6)


def test_torch_gradients_stay_finite_with_negative_pass_through_inputs():
    # w0 is negative in every extended model; log must never touch it.
    x = torch.tensor([[1e5, -1.0, 99.0], [1e3, -0.5, 100.0]], requires_grad=True)
    out = util.transform_emulator_inputs(x, ["N_tracers", "w0", "hrdrag"], ["N_tracers"])
    out.sum().backward()
    assert torch.isfinite(x.grad).all()
    np.testing.assert_allclose(out[:, 1].detach().numpy(), [-1.0, -0.5])
    np.testing.assert_allclose(x.grad[:, 0].numpy(), [1e-5, 1e-3], rtol=1e-5)


def test_rejects_unknown_and_nonpositive_inputs():
    x = np.array([[1e5, 0.3, 99.0]])
    with pytest.raises(ValueError, match="not in param_names"):
        util.transform_emulator_inputs(x, PARAMS, ["Ok"])
    with pytest.raises(ValueError, match="strictly positive"):
        util.transform_emulator_inputs(np.array([[0.0, 0.3, 99.0]]), PARAMS, ["N_tracers"])
