"""`util.effective_redshift`: DESI Eq. (2.1) in the fiducial frame.

See shapefit CHANGELOG §159. `util.effective_redshift` replaced
`bao.core._desi_z_eff_from_nz`, which took the fiducial shell volumes from
cosmoprimo at runtime. The REF values below were produced by that function
immediately before it was removed; `util.effective_redshift` reads the same
volumes from the vendored `Vol_bin_file` column instead, so it must reproduce
them to float precision. A change to those numbers is a change to every
training label's redshift, not a refactor.
"""
import numpy as np
import pytest

from tracer_forecast_emulator import util

# Probe points: DR1 N times these factors (the training box's edges when the REF
# values were produced; the probes are fixed here so the box can move freely).
PROBE_FACTORS = {
    "BGS": (0.45, 1.6), "LRG1": (0.35, 1.5), "LRG2": (0.35, 1.5), "LRG3": (0.35, 1.5),
    "LRG3_ELG1": (0.5, 1.45), "ELG2": (0.45, 1.35), "QSO": (0.28, 1.25),
}

# (z_eff at the low probe, at DR1 N, at the high probe)
REF = {
    "BGS": (0.2940769946819008, 0.29536773555307, 0.2959732381609905),
    "LRG1": (0.5097522935301753, 0.509569609537331, 0.5095204126419718),
    "LRG2": (0.7061143757510349, 0.7058555174671002, 0.705788451682472),
    "LRG3": (0.9009544288326526, 0.9184500041455835, 0.9255297925027008),
    "LRG3_ELG1": (0.9231909478647998, 0.9292796481906741, 0.9320255836901514),
    "ELG2": (1.3081624440024724, 1.3166762543586958, 1.3205905957090283),
    "QSO": (1.4891745250297725, 1.4903737644746182, 1.4907470584697042),
}

# DESI DR1 published z_eff (DESI 2024 III Table 1; LRG3 from 2024 V Table 1).
PUBLISHED = {"BGS": 0.295, "LRG1": 0.510, "LRG2": 0.706, "LRG3": 0.9185,
             "LRG3_ELG1": 0.930, "ELG2": 1.317, "QSO": 1.491}


@pytest.mark.parametrize("tracer", sorted(REF))
def test_reproduces_the_removed_core_function(tracer):
    n_dr1 = util.ntracers(tracer, "dr1")
    lo, hi = (f * n_dr1 for f in PROBE_FACTORS[tracer])
    got = [util.effective_redshift(tracer, n, "dr1") for n in (lo, n_dr1, hi)]
    np.testing.assert_allclose(got, REF[tracer], rtol=1e-12, atol=0)


@pytest.mark.parametrize("tracer", sorted(REF))
def test_dr1_density_matches_published(tracer):
    assert util.effective_redshift(tracer, None) == pytest.approx(PUBLISHED[tracer], rel=1.5e-3)
    assert util.effective_redshift(tracer, None) == util.effective_redshift(tracer, util.ntracers(tracer, "dr1"))


def test_array_and_tensor_broadcast_match_scalar():
    torch = pytest.importorskip("torch")
    n = util.ntracers("ELG2", "dr1") * np.array([[0.5, 1.0], [1.2, 1.5]])
    scalar = np.vectorize(lambda x: util.effective_redshift("ELG2", float(x)))(n)
    np.testing.assert_allclose(util.effective_redshift("ELG2", n), scalar, rtol=1e-13)

    t = torch.tensor(n, dtype=torch.float64, requires_grad=True)
    out = util.effective_redshift("ELG2", t)
    assert out.shape == t.shape and out.dtype == t.dtype
    np.testing.assert_allclose(out.detach().numpy(), scalar, rtol=1e-13)
    out.sum().backward()          # differentiable in N, for design gradients
    assert torch.all(torch.isfinite(t.grad)) and torch.any(t.grad != 0)


def test_desi_data_label_alias():
    assert util.effective_redshift("LRG3+ELG1") == util.effective_redshift("LRG3_ELG1")


def test_tensor_tables_are_cached_per_device_and_dtype():
    """The tensor path must not rebuild/upload its tables on every call."""
    torch = pytest.importorskip("torch")
    util._EFFECTIVE_REDSHIFT_TENSORS.clear()
    n = torch.tensor([util.ntracers("QSO", "dr1")], dtype=torch.float64)
    first = util.effective_redshift("QSO", n)
    tabs = util._EFFECTIVE_REDSHIFT_TENSORS[("QSO", "dr1", "cpu", torch.float64)]
    again = util.effective_redshift("QSO", n * 1.3)
    assert util._EFFECTIVE_REDSHIFT_TENSORS[("QSO", "dr1", "cpu", torch.float64)] is tabs
    util.effective_redshift("QSO", n.to(torch.float32))
    assert ("QSO", "dr1", "cpu", torch.float32) in util._EFFECTIVE_REDSHIFT_TENSORS
    assert float(first) == pytest.approx(util.effective_redshift("QSO", float(n)), rel=1e-12)
    assert float(again) == pytest.approx(util.effective_redshift("QSO", float(n) * 1.3), rel=1e-12)
