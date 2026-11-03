"""Curved reference kernels (bao/§136, §140): thecov's box is Euclidean, so a
curved build places the randoms at radius chi or D_M, and the two are named
and resolved apart from every flat kernel."""
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
# Repo root only, for `import util` (see test_fourier_eval_windowed.py).
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from tracer_forecast_emulator.bao import thecov_kernels as tk  # noqa: E402
import util  # noqa: E402


def test_curved_names_carry_omega_k_and_placement():
    p = util.thecov_kernel_path("BGS", 1.0, 0.01, "bao", 0.3, 0.2966,
                                omega_k=-0.2275, placement="chi")
    assert p.name == "kernels_BGS_n1.0_kmin0.01_kmax0.3_om0.2966_ok-0.2275_chi.npz"
    q = util.thecov_kernel_path("BGS", 1.0, 0.01, "bao", 0.36, 0.3143,
                                omega_k=0.287, placement="dm")
    assert q.name == "kernels_BGS_n1.0_kmin0.01_kmax0.36_om0.3143_ok+0.2870_dm.npz"
    flat = util.thecov_kernel_path("BGS", 1.0, 0.01, "bao", 0.3, 0.2966)
    assert flat.name == "kernels_BGS_n1.0_kmin0.01_kmax0.3_om0.2966.npz"


@pytest.mark.parametrize("kw", [dict(omega_k=-0.2), dict(placement="chi"),
                                dict(omega_k=-0.2, placement="mid"),
                                dict(omega_k=-0.2, placement="chi", w0=-1.0, wa=0.0)])
def test_curved_names_refuse_incomplete_or_mixed_requests(kw):
    with pytest.raises(ValueError):
        util.thecov_kernel_path("BGS", 1.0, 0.01, "bao", 0.3, 0.2966, **kw)


def test_placement_is_the_radius_the_randoms_get():
    from cosmoprimo.fiducial import DESI
    c = DESI().clone(Omega_m=0.2966, Omega_k=-0.2275)
    z = np.array([0.1, 0.25, 0.4])
    chi = tk._kernel_cosmology(0.2966, omega_k=-0.2275, placement="chi")
    dm = tk._kernel_cosmology(0.2966, omega_k=-0.2275, placement="dm")
    assert np.array_equal(chi.comoving_radial_distance(z), c.comoving_radial_distance(z))
    assert np.array_equal(dm.comoving_radial_distance(z), c.comoving_angular_distance(z))
    assert not np.allclose(chi.comoving_radial_distance(z), dm.comoving_radial_distance(z),
                           rtol=1e-4)
    with pytest.raises(ValueError):
        tk._kernel_cosmology(0.2966, omega_k=-0.2275)
