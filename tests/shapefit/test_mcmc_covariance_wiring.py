"""S135 regression: the covariance the chains sample must be the one requested.

`mcmc.build()` omitted `windowed_cov=` from its `build_shapefit_likelihood`
call, so every thecov-series chain from S108 to S135 sampled desilike's
UNWINDOWED Gaussian+SSC. It survived that long because nothing automated ever
exercised the windowed path -- every check compared chains to other chains,
where the missing window cancels.

These tests are cheap (no sampling) and assert on the returned likelihood
object, not on the flag.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "shapefit")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TRACER = "LRG2"


def _kernels_present():
    try:
        import compare_to_desi as ctd  # noqa: F401
        from util import thecov_kernel_path
    except Exception:
        return False
    return thecov_kernel_path(TRACER, 1.0, 0.01, "shapefit").exists()


needs_kernels = pytest.mark.skipif(
    not _kernels_present(),
    reason="thecov kernels for LRG2 are a data dependency, not computable here")


@needs_kernels
def test_windowed_cov_flag_reaches_the_likelihood():
    """windowed_cov=True must produce thecov's covariance, not desilike's."""
    import mcmc

    off = mcmc.build(TRACER, cosmo="dr1_map", windowed_cov=False)
    # windowed_cov with no wmatrix is S149's covariance-only corner, which
    # build_shapefit_likelihood refuses unless asked (S163). Asked for here on
    # purpose: this asserts the flag's WIRING, not that the forecast is one
    # anybody should quote.
    on = mcmc.build(TRACER, cosmo="dr1_map", windowed_cov=True,
                    allow_mixed_window=True)

    assert off["cov_label"] == "desilike-unwindowed+ssc"
    assert on["cov_label"] == "thecov-windowed"
    # S112: the windowed path drops SSC. Its presence is the tell that the
    # unwindowed ObservablesCovarianceMatrix was built instead.
    assert "C_SSC" in off["cov_components"]
    assert "C_SSC" not in on["cov_components"]

    d_off = np.diag(np.asarray(off["cov_components"]["C_gauss"], float))
    d_on = np.diag(np.asarray(on["cov_components"]["C_gauss"], float))
    # S135 measured 3.34x on LRG2 at dr1_map. Assert only that they differ by a
    # lot, so the test does not break on a legitimate covariance change.
    assert np.median(d_off / d_on) > 2.0


@needs_kernels
def test_cov_override_wins_and_is_labelled():
    """An explicit covariance must not be silently replaced by either path."""
    import mcmc

    base = mcmc.build(TRACER, cosmo="dr1_map", windowed_cov=False)
    n = np.asarray(base["cov_components"]["C_total"], float).shape[0]
    fake = np.eye(n) * 3.0
    got = mcmc.build(TRACER, cosmo="dr1_map", cov_override=fake,
                     windowed_cov=True)
    assert got["cov_label"] == "override"
    assert np.allclose(np.asarray(got["cov_components"]["C_total"], float), fake)


@needs_kernels
def test_sweep_stamps_the_covariance_into_its_result():
    """The JSON must record WHICH covariance was sampled (S135 provenance)."""
    import mcmc

    out = mcmc.sweep(TRACER, seeds=[42], nwalkers=None, niter=4, burn=0.5,
                     theory="rept", cosmo="dr1_map", windowed_cov=True,
                     allow_mixed_window=True)
    assert out["cov"] == "thecov-windowed"
