"""S146: `make_log_prob` must not add priors that desilike already applied.

`desilike`'s likelihood `__call__` returns the log-POSTERIOR
(`likelihoods/base.py:413`), so a sampler wrapper that adds its own prior sum on
top counts every sampled prior twice. A Gaussian of width s applied twice acts
as width s/sqrt(2); measured at Fisher level that is 8.8-9.8% too tight on
sigma(m). Uniform priors are immune, so the tests below have to use a
GAUSSIAN-priored parameter off its centre or they pass either way.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shapefit"))


@pytest.fixture(scope="module")
def built():
    import mcmc
    info = mcmc.build("LRG2", "rept", cosmo="dr1_map", marg_linear=True)
    lik = info["likelihood"]
    log_prob, names, fid = mcmc.make_log_prob(lik, info["params"])
    prm = {str(p): p for p in lik.varied_params}
    return lik, log_prob, names, dict(fid), prm


def _gaussian_sampled(prm, names):
    return [n for n in names
            if getattr(prm[n].prior, "dist", None) == "norm"]


def test_the_likelihood_really_returns_the_log_posterior(built):
    """The premise. If desilike ever returns a bare loglike, the fix inverts."""
    lik, _, names, fid, prm = built
    g = _gaussian_sampled(prm, names)
    assert g, "no Gaussian-priored sampled parameter -- this test proves nothing"
    p = dict(fid)
    p[g[0]] = fid[g[0]] + 2.0 * float(prm[g[0]].prior.scale)
    val = float(lik(**p))
    ll = float(np.ravel(lik.loglikelihood)[0])
    lpr = float(np.ravel(lik.logprior)[0])
    assert val == pytest.approx(ll + lpr, rel=1e-10), (
        "desilike's __call__ is no longer loglike+logprior; S146's fix assumes it is")


def test_log_prob_does_not_re_add_the_prior(built):
    """The regression. Off-centre in a Gaussian prior, log_prob == lik()."""
    lik, log_prob, names, fid, prm = built
    g = _gaussian_sampled(prm, names)
    tgt = g[0]
    for nsig in (1.0, 2.0):
        p = dict(fid)
        p[tgt] = fid[tgt] + nsig * float(prm[tgt].prior.scale)
        x = np.array([p[n] for n in names], dtype=float)
        got = log_prob(x)
        want = float(lik(**p))
        assert got == pytest.approx(want, rel=1e-10), (
            f"log_prob at {tgt}{nsig:+.0f}sigma is {got:.6f} against lik() "
            f"{want:.6f}; the difference {got - want:.6f} is the prior counted "
            "a second time")


def test_out_of_range_is_still_rejected_before_the_likelihood(built):
    """`lp` is kept for early rejection -- dropping it entirely would be worse."""
    _, log_prob, names, fid, prm = built
    hard = [n for n in names
            if getattr(prm[n].prior, "dist", None) == "uniform"]
    assert hard, "no uniform-priored parameter to push out of bounds"
    p = dict(fid)
    p[hard[0]] = float(prm[hard[0]].prior.limits[1]) + 1.0
    x = np.array([p[n] for n in names], dtype=float)
    assert log_prob(x) == -np.inf
