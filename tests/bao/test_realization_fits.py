"""`bao/realization_fits.py`: the fitter, the outlier rate and the reported Fisher error.

The fast tests use a toy linear model, where the best fit has a closed form, and
offsets drawn from known mixtures. The slow one builds a real likelihood.
"""
from __future__ import annotations

import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest

from tracer_forecast_emulator.bao import realization_fits as rf

LO, HI = np.array([-0.2]), np.array([0.2])


def _linear_problem(noise=0.02):
    """12 data points, linear in q, b1 (with a prior) and two broadband terms."""
    rng = np.random.default_rng(3)
    dq, db, *bb = rng.normal(size=(4, 12))
    bb = np.stack(bb, axis=1)
    cov = noise ** 2 * (np.eye(12) + 0.3)
    prior_sigma = 0.05
    # Marginalized Fisher error of q: broadband free, b1 with its prior.
    J = np.column_stack([dq, db, bb])
    F = J.T @ np.linalg.solve(cov, J)
    F[1, 1] += prior_sigma ** -2
    model = lambda p: p["qiso"] * dq + p["b1"] * db
    return rf.Problem(model=model, truth={"qiso": 1.0, "b1": 2.0}, names=["qiso", "b1"],
                      priors={"b1": (2.0, prior_sigma)}, lo=np.array([0.8, 0.0]),
                      hi=np.array([1.2, 4.0]), broadband=bb, cov_draw=cov, cov_fit=cov,
                      cov_q=np.linalg.inv(F)[:1, :1]), J, F, cov


def test_fit_is_the_closed_form_solution_of_a_linear_model():
    pb, J, F, cov = _linear_problem()
    for seed in range(5):
        d = pb.draw(seed)
        exact = np.linalg.solve(F, J.T @ np.linalg.solve(cov, d - pb.mean))[:2]
        np.testing.assert_allclose(pb.fit(d)[:2] - pb.x_true, exact, atol=1e-7)


def test_broadband_in_the_data_does_not_move_the_fit():
    pb, *_ = _linear_problem()
    d = pb.draw(0)
    np.testing.assert_allclose(pb.fit(d + pb.broadband @ [5.0, -3.0])[:2], pb.fit(d)[:2], atol=1e-7)


def test_linear_model_scatters_by_its_fisher_error():
    pb, *_ = _linear_problem()
    q = np.array([pb.fit(pb.draw(s))[0] for s in range(400)])
    assert q.std(ddof=1) == pytest.approx(np.sqrt(pb.cov_q[0, 0]), rel=0.12)  # 3.4 sigma


def _offsets(rate, s, n, seed=0):
    rng = np.random.default_rng(seed)
    x = np.where(rng.random(n) < rate, rng.uniform(-0.2, 0.2, n), rng.normal(0, s, n))
    return np.clip(x, LO, HI)[:, None]


@pytest.mark.parametrize("rate", [0.03, 0.1])
def test_outlier_rate_recovers_a_known_mixture(rate):
    f, lo, hi = rf.outlier_rate(_offsets(rate, 0.03, 4000), np.array([[0.03 ** 2]]), LO, HI)
    assert lo < f < hi
    assert f == pytest.approx(rate, abs=0.02)


@pytest.mark.parametrize("s, max_rate", [(0.03, 0.005), (0.08, 0.06)])
def test_outlier_rate_of_gaussian_fits_is_consistent_with_zero(s, max_rate):
    """At 8% the fit range is only 2.5 sigma wide, 1% of a Gaussian lands on its edge,
    and one sample of 4,000 can allow a rate of a few percent."""
    out = np.array([rf.outlier_rate(_offsets(0.0, s, 4000, seed), np.array([[s ** 2]]), LO, HI)
                    for seed in range(40)])
    # Zero is the boundary of two free weights, outliers inside the range and on its
    # edge, so the 68% range reaches it in 69% (both free) to 84% (one) of the samples.
    assert np.mean(out[:, 1] == 0.0) > 0.5
    assert out[:, 0].max() < max_rate


def _fake_run(tracer="BGS", q=("qiso",), K=200):
    d = len(q)
    rng = np.random.default_rng(1)
    truth = np.full(d, 1.1)
    res = np.column_stack([truth * (1 + 0.02 * rng.normal(size=(K, d))), np.full(K, 2.0),
                           np.zeros((K, 2)), np.ones(K), np.full(K, 50)])
    return dict(res=res, tracer=tracer, fit_cov="theta", nl=np.array([*q, "b1"]), qn=np.array(q),
                sample=str({"Om": 0.45, "hrdrag": 99.08, "Ok": 0.0, "w0": -1.0, "wa": 0.0,
                            "N_tracers": 3e5}),
                cov_q=np.diag((0.02 * truth) ** 2), truth=truth,
                lo=np.append(0.8 * truth, 0.0), hi=np.append(1.2 * truth, 4.0))


def test_report_reads_a_saved_run_and_plots_mixed_tracers(tmp_path, capsys):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, **_fake_run())
    np.savez(b, **_fake_run("ELG2", ("qpar", "qper")))
    rf.main(["report", str(a), str(b), "--plot", str(tmp_path / "t.png")])
    out = capsys.readouterr().out
    assert "BGS N=300,000 Om=0.45" in out and "qpar" in out and "2.00%" in out
    assert (tmp_path / "t.png").stat().st_size > 0


def test_run_refuses_to_overwrite_and_leaves_lya_out(tmp_path, monkeypatch):
    monkeypatch.setattr(rf, "run_fits", lambda *a, **k: pytest.fail("fits were started"))
    out = tmp_path / "x.npz"
    out.write_bytes(b"kept")
    for argv in (["run", "BGS", "--out", str(out)], ["run", "Lya_QSO"]):
        with pytest.raises(SystemExit):
            rf.main(argv)
    assert out.read_bytes() == b"kept"


@pytest.mark.slow
def test_the_fisher_error_is_the_labels():
    """BGS at DR1's count, off the fiducial: the dilation covariance is the label
    Fisher's, data without noise are fitted back to the truth, and the broadband
    enters the model as the fit assumes, linearly and independently of q."""
    pytest.importorskip("desilike", reason="needs the emulator env")
    from tracer_forecast_emulator import util
    from tracer_forecast_emulator.bao import fourier_space as fs
    sample = {**util.fiducial_sample("bao"), "Om": 0.36, "N_tracers": util.dr1_ntracers("BGS")}
    try:
        pb = rf.build_problem("BGS", sample)
    except FileNotFoundError as exc:
        pytest.skip(f"needs the cached thecov kernels: {exc}")
    label = fs.run_fisher(sample, tracer_bin="BGS")
    # sigma(D_H/r_d) of an isotropic fit is the dilation's fractional error times D_H/r_d.
    fraction = np.sqrt(label["cov_DH_over_rd_DH_over_rd"]) / label["DH_over_rd_fid"]
    assert np.sqrt(pb.cov_q[0, 0]) / pb.truth["qiso"] == pytest.approx(fraction, rel=1e-6)
    np.testing.assert_allclose(pb.fit(pb.mean)[0], pb.truth["qiso"], rtol=1e-5)

    at = {**pb.truth, "qiso": 1.05 * pb.truth["qiso"]}
    linear = [n for n in pb.truth if n[:2] in ("al", "bl")]
    k = int(np.argmax(np.abs(pb.broadband).sum(axis=0)))
    shift = pb.model({**at, linear[k]: 2.0}) - pb.model(at)
    np.testing.assert_allclose(shift, 2 * pb.broadband[:, k], atol=1e-6 * np.abs(shift).max())
