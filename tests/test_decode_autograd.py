"""util.transform_emulator_targets_inverse on tensors: same values as the numpy path, and
differentiable, since bedcosmo takes gradients of the EIG through the decode."""
import numpy as np
import pytest
import torch

from tracer_forecast_emulator import util

NAMES = ["sigma_a", "sigma_b", "rho_ab"]
LINTHRESH = np.array([0.02, 0.5, 1.0])


def _targets():
    rng = np.random.default_rng(0)
    return rng.normal(0.0, 1.5, (16, 3))


@pytest.mark.parametrize("ceiling", [None, 10.0])
def test_tensor_decode_matches_numpy(ceiling):
    y = _targets()
    kwargs = dict(log_normalize=True, sigma_ceiling=ceiling)
    ref = util.transform_emulator_targets_inverse(y, NAMES, y_linthresh=LINTHRESH, **kwargs)
    out = util.transform_emulator_targets_inverse(
        torch.from_numpy(y), NAMES, y_linthresh=torch.from_numpy(LINTHRESH), **kwargs
    )
    np.testing.assert_allclose(out.numpy(), ref, rtol=1e-12)


def test_tensor_decode_is_differentiable():
    y = torch.from_numpy(_targets()).requires_grad_()

    def decode(t):
        return util.transform_emulator_targets_inverse(
            t, NAMES, log_normalize=True, y_linthresh=torch.from_numpy(LINTHRESH),
            sigma_floor=None,
        )

    assert torch.autograd.gradcheck(decode, (y,))
