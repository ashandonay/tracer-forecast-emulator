"""bao/§128: the hand-built config Fisher equals desilike's own.

`config_space.bundle_fisher_sigmas` assembles the ξ likelihood by hand (5-point FD
Jacobian, pcs2 broadband columns, Table 5 priors, Schur complement). This builds the
same analysis entirely in desilike -- DampedBAOWigglesTracerCorrelationFunctionMultipoles
with broadband="pcs2" restricted to DESI's Table 5 set, the bundle's W as the
observable's window matrix, ObservablesGaussianLikelihood on the same Grieb covariance,
desilike.Fisher -- and requires the marginalised σ_q and ρ to agree.

Measured over all six tracers, Ω_m 0.2-0.5 and N×0.6-1.3 (§128): σ_q ≤3.4e-4,
ρ ≤3e-4, the residual of the directly computed pcs2 spline columns (§125).

Parameters are set on the THEORY's init.params before the pipeline is built;
updates made through a built likelihood's all_params did not take effect.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_BUNDLE_DIR = Path.home() / "data" / "desi" / "bao_dr1" / "likelihoods"


def _desilike_cov_q(gen, info, C):
    from desilike import Fisher
    from desilike.theories.galaxy_clustering import DampedBAOWigglesTracerCorrelationFunctionMultipoles
    from desilike.observables.galaxy_clustering import TracerCorrelationFunctionMultipolesObservable
    from desilike.observables.galaxy_clustering.window import WindowedCorrelationFunctionMultipoles
    from desilike.likelihoods import ObservablesGaussianLikelihood
    from tracer_forecast_emulator.bao.fourier_space import _cov_q_from_fisher_matrix

    b, P, iso = gen.bundle, dict(info["params"]), gen.apmode == "qiso"
    theory = DampedBAOWigglesTracerCorrelationFunctionMultipoles(
        template=info["template"], mode="recsym",
        smoothing_radius=float(gen.cfg["smoothing_scale"]), model="fog-damping", broadband="pcs2")
    fitted = {int(l) for l in b["obs_ells"]}
    tp = theory.init.params
    for n in [str(q) for q in tp]:
        if n[:2] in ("al", "bl"):
            keep = (n[:2] == "bl" and int(n[2]) in fitted) or (n in ("al2_0", "al2_1") and 2 in fitted)
            tp[n].update(fixed=not keep, **({"prior": None} if keep else {}))
    tp["sigmaper"].update(fixed=False, prior={"dist": "norm", "loc": P["sigmaper"], "scale": 1.0})
    tp["sigmapar"].update(fixed=False, prior={"dist": "norm", "loc": P["sigmapar"], "scale": 2.0})
    tp["sigmas"].update(fixed=False, prior={"dist": "norm", "loc": P["sigmas"], "scale": 2.0})
    tp["dbeta"].update(fixed=iso)
    wm = WindowedCorrelationFunctionMultipoles(
        wmatrix=np.asarray(b["W"]).T, s=[np.asarray(s) for s in b["obs_s"]],
        ells=tuple(int(l) for l in b["obs_ells"]), sin=np.asarray(b["th_s"][0]),
        ellsin=tuple(int(l) for l in b["th_ells"]), theory=theory)
    like = ObservablesGaussianLikelihood(
        observables=TracerCorrelationFunctionMultipolesObservable(data=P, wmatrix=wm), covariance=C)
    res = Fisher(like)(**P)
    names = [str(n) for n in res.names()]
    assert len(names) == (7 if iso else 13), names   # DESI 2024 III Table 5
    return _cov_q_from_fisher_matrix(-np.asarray(res._hessian), names,
                                     bao_internal=["qiso"] if iso else ["qpar", "qper"])


@pytest.mark.slow
@pytest.mark.skipif(not (_BUNDLE_DIR.is_dir() and any(_BUNDLE_DIR.glob("*.h5"))),
                    reason="DESI DR1 correlation bundles not available")
@pytest.mark.parametrize("tracer,Om", [("LRG2", 0.3152), ("LRG2", 0.4), ("BGS", 0.25)])
def test_hand_config_fisher_equals_desilike(tracer, Om):
    import util
    from tracer_forecast_emulator.bao import config_space as cs, core
    gen = cs.xi_sigma_generator(tracer)
    N = gen._N_fid
    th, hr = core._to_bao_cosmo_params({**core.PARAM_DEFAULTS, **cs._FID, "Om": Om})
    info = core.build_bao_likelihood(
        N_tracers=N, theta_cosmo=th, hrdrag=hr, tracer_bin=tracer, zrange=gen.cfg["zrange"],
        z_eff=float(util.effective_redshift(tracer, n_tracers=N)), area=cs._tracer_area(tracer),
        apmode=gen.apmode, lean=True)
    C = gen.grieb_cov(info, N_tracers=N)
    hand = np.asarray(cs.bundle_fisher_sigmas(tracer, cov_override=C, info=info, bundle=gen.bundle)["cov_q"])
    desi = _desilike_cov_q(gen, info, C)
    np.testing.assert_allclose(np.sqrt(np.diag(hand)), np.sqrt(np.diag(desi)), rtol=1e-3)
    if hand.shape[0] == 2:
        rho = lambda c: c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])
        assert rho(hand) == pytest.approx(rho(desi), abs=1e-3)
