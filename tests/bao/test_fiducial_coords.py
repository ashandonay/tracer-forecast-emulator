"""`build_bao_likelihood(coords='fiducial')` (bao/§135, §137): the forecast in
DESI's fiducial coordinates with theta's spectrum AP-remapped in.

The pieces are checked against closed forms; that the assembled forecast equals
`fid_frame_check.py`'s validated arm (to 6e-7) is recorded in bao/§137, since it
needs the thecov kernels at an off-fiducial point.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
# Repo root only, for `import util` (see test_fourier_eval_windowed.py).
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tracer_forecast_emulator.bao import core  # noqa: E402

K = np.arange(0.0125, 0.3, 0.005)


def test_remap_is_identity_at_unit_dilation():
    poles = np.array([1e4 * np.exp(-K / 0.1), 3e3 * np.exp(-K / 0.1), 5e2 * K])
    out = core.ap_remap_poles(K, poles, 1.0, 1.0)
    np.testing.assert_allclose(out, poles, rtol=1e-12, atol=1e-9)


def test_isotropic_dilation_of_a_linear_spectrum():
    # P(k) = k, monopole only: P_obs(k) = P(k/a) / a^3 = k a^-4. Linear in k, so
    # the interpolation (and the extrapolation past the grid) is exact.
    a = 0.9
    poles = np.array([K, np.zeros_like(K), np.zeros_like(K)])
    out = core.ap_remap_poles(K, poles, a, a)
    np.testing.assert_allclose(out[0], K * a ** -4, rtol=1e-10)
    np.testing.assert_allclose(out[1:], 0.0, atol=1e-12)


def test_dilation_is_one_at_the_fiducial():
    theta, _ = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    cosmo = core.get_cosmo(("DESI", dict(theta)))
    qpar, qper = core.fiducial_frame_dilation(cosmo, 0.706)
    assert abs(qpar - 1) < 1e-10 and abs(qper - 1) < 1e-10


@pytest.mark.parametrize("kwargs", [dict(windowed_cov=False), dict(coords="neither")])
def test_fiducial_coords_refuse_paths_they_do_not_cover(kwargs):
    theta, hrdrag = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **core.FID_COSMOLOGY})
    call = {"coords": "fiducial", **kwargs}
    with pytest.raises(ValueError, match="coords"):
        core.build_bao_likelihood(1e6, theta, hrdrag, tracer_bin="LRG2", **call)
