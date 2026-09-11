"""The scale_data.py inverse must hold on torch tensors, gradients included.

`scale_data.py` can rewrite a dataset with `y` scaled by a function of the
inputs (`'sigma_*:hrdrag'` in production), and everything downstream divides
that factor back out. bedcosmo's likelihood is one of those consumers, and it
calls the inverse on torch tensors inside a path that is NOT under `no_grad`
-- so the inverse has to survive autograd, not merely produce the right number.

This is tested because the obvious implementations break it silently in two
different ways, and neither is visible to a numpy-only suite:

  1. Coercing the inputs (`np.asarray(x_raw, ...)`) severs the graph -- and on
     CUDA moves the tensor to host.
  2. Clamping the sigma columns with an in-place `y[..., col] = ...` makes
     autograd refuse the backward pass outright. A first attempt at torch
     support shipped with exactly this, passing 27 green tests, because nothing
     called `.backward()`. It failed for every non-None sigma_floor/ceiling --
     i.e. for bedcosmo's one and only call signature.

So the assertions that matter here are `backward()` completing WITH the clamps
set, and numpy/torch agreeing to the bit.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import scale_data  # noqa: E402
import util  # noqa: E402

torch = pytest.importorskip("torch")

PARAMS = ["N_tracers", "Om", "hrdrag"]
TARGETS = ["sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM"]
SPEC = ["sigma_*:hrdrag"]

# Exercises every node type the expression language has: var, lit, call, unary,
# and each binop -- so a type-specific op anywhere in the evaluator shows up.
EXPRESSIONS = [
    "hrdrag",
    "N_tracers^0.3",
    "1/exp(Om)",
    "hrdrag/log(hrdrag)",
    "(hrdrag/exp(Om))^2",
    "-hrdrag + 2*hrdrag",
]

X = np.array([[7.0e5, 0.30, 10.0], [9.0e5, 0.45, 500.0], [3.0e5, 0.80, 999.0]])


def _env(x):
    return {p: x[..., i] for i, p in enumerate(PARAMS)}


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_evaluator_agrees_between_numpy_and_torch(expr):
    got_np = np.asarray(scale_data.eval_scale_expression(expr, _env(X)), dtype=float)
    got_t = scale_data.eval_scale_expression(
        expr, _env(torch.tensor(X, dtype=torch.float64))
    )
    assert np.allclose(got_np, got_t.detach().numpy())


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_evaluator_is_differentiable(expr):
    xg = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    scale_data.eval_scale_expression(expr, _env(xg)).sum().backward()
    assert xg.grad is not None and torch.isfinite(xg.grad).all()


def test_factor_matrix_matches_between_types_and_leaves_rho_alone():
    f_np = util.scale_factors_for(SPEC, X, PARAMS, TARGETS)
    f_t = util.scale_factors_for(
        SPEC, torch.tensor(X, dtype=torch.float64), PARAMS, TARGETS
    )
    assert np.allclose(f_np, f_t.numpy())
    # rho carries no hrdrag dependence, so its column must be exactly 1.0 --
    # scaling it would also be unrepresentable, since rho_ decodes through tanh.
    assert np.array_equal(f_np[:, TARGETS.index("rho_DH_DM")], np.ones(len(X)))


@pytest.mark.parametrize("shape", [(3,), (4, 3), (2, 5, 3)])
def test_leading_dimensions_are_preserved_and_consistent(shape):
    x_np = np.random.default_rng(0).uniform(1.0, 10.0, size=shape)
    f_np = util.scale_factors_for(SPEC, x_np, PARAMS, TARGETS)
    f_t = util.scale_factors_for(SPEC, torch.tensor(x_np), PARAMS, TARGETS)
    expected = shape[:-1] + (len(TARGETS),)
    assert f_np.shape == expected
    assert tuple(f_t.shape) == expected


def test_roundtrip_is_exact():
    y = np.array([[0.51, 0.20, -0.42], [1.30, 0.44, -0.55], [9.10, 3.20, -0.70]])
    factor = util.scale_factors_for(SPEC, X, PARAMS, TARGETS)
    back = util.unscale_targets(y * factor, SPEC, X, PARAMS, TARGETS)
    assert np.allclose(back, y, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    "sigma_floor,sigma_ceiling",
    [(None, None), (1e-4, None), (None, 1e8), (1e-4, 1e8)],
)
def test_decode_and_unscale_backward_survives_the_clamps(sigma_floor, sigma_ceiling):
    """(1e-4, 1e8) is bedcosmo's actual call -- the case the in-place clamp broke."""
    xg = torch.tensor(X, dtype=torch.float64, requires_grad=True)
    out = util.decode_and_unscale(
        torch.zeros(len(X), len(TARGETS), dtype=torch.float64),
        np.zeros(len(TARGETS)),
        np.ones(len(TARGETS)),
        TARGETS,
        log_normalize=False,
        y_linthresh=None,
        sigma_floor=sigma_floor,
        sigma_ceiling=sigma_ceiling,
        scale_expressions=SPEC,
        x_raw=xg,
        param_names=PARAMS,
    )
    out.sum().backward()
    assert xg.grad is not None and torch.isfinite(xg.grad).all()


def test_decode_and_unscale_clamps_identically_in_numpy_and_torch():
    """Including the non-finite handling, which is where the two APIs differ most."""
    y = np.array([[1e-9, 5.0, -0.5], [1e20, np.inf, -0.6], [np.nan, 2.0, -0.7]])
    kw = dict(
        log_normalize=False,
        y_linthresh=None,
        sigma_floor=1e-4,
        sigma_ceiling=1e8,
        scale_expressions=SPEC,
        param_names=PARAMS,
    )
    # y_mu/y_sigma are identity here so the decode passes y through untouched,
    # isolating the unscale + clamp under test.
    a = util.decode_and_unscale(
        y, np.zeros(len(TARGETS)), np.ones(len(TARGETS)), TARGETS, x_raw=X, **kw
    )
    b = util.decode_and_unscale(
        torch.tensor(y),
        np.zeros(len(TARGETS)),
        np.ones(len(TARGETS)),
        TARGETS,
        x_raw=torch.tensor(X),
        **kw,
    )
    assert np.allclose(np.asarray(a), b.numpy(), equal_nan=True)


def test_unscaled_checkpoints_are_untouched():
    """Empty scale_expressions must be a no-op, so existing checkpoints are safe."""
    y = np.array([[0.5, 0.2, -0.42]])
    assert util.unscale_targets(y, [], X[:1], PARAMS, TARGETS) is y
    assert util.scale_factors_for([], X, PARAMS, TARGETS) is None
