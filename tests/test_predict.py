"""`util.predict` is the decode every consumer used to hand-roll.

It must equal that chain exactly -- `load_model`, `standardize_emulator_inputs`
(log_inputs), forward under no_grad, `decode_and_unscale` (target transforms,
scale_expressions) -- because eval.py and plotting/check_nz_scaling.py now go
through it and their outputs must not move. The checkpoints here are built the
way train.py builds them (train.standardize + the same payload keys), on a
randomly initialized net: the decode is what is under test, not the fit.
"""

import warnings

import numpy as np
import pytest

from tracer_forecast_emulator import util  # noqa: E402

torch = pytest.importorskip("torch")
train = pytest.importorskip("tracer_forecast_emulator.train")

PARAMS = ["N_tracers", "Om", "hrdrag"]
TARGETS = ["sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM"]


def _data(seed=0, n=200):
    rng = np.random.default_rng(seed)
    x = np.column_stack([
        10 ** rng.uniform(3, 7, n),
        rng.uniform(0.1, 0.9, n),
        rng.uniform(80, 120, n),
    ]).astype(np.float32)
    y = np.column_stack([
        10 ** rng.uniform(-3, 1, n), 10 ** rng.uniform(-3, 1, n), rng.uniform(-0.5, 0.5, n),
    ]).astype(np.float32)
    return x, y


def _ckpt(log_inputs=(), log_normalize=False, scale_expressions=(), clamp=True):
    x_tr, y_tr = _data(0)
    x_te, y_te = _data(1, 50)
    *_, stats = train.standardize(
        x_tr, y_tr, x_te, y_te, TARGETS, log_normalize=log_normalize,
        param_names=PARAMS, log_inputs=list(log_inputs),
    )
    torch.manual_seed(0)
    kwargs = {"width": 8, "n_blocks": 2, "expand": 2, "dropout": 0.0}
    net = util.build_model("bao", "resnet", in_dim=len(PARAMS), out_dim=len(TARGETS), **kwargs)
    ckpt = {
        **util.NETWORK_CHECKPOINT_IDENTITY,
        "analysis": "bao",
        "architecture": "resnet",
        "model_kwargs": kwargs,
        "state_dict": net.state_dict(),
        "param_names": PARAMS,
        "target_names": TARGETS,
        "x_mu": torch.from_numpy(stats["x_mu"]),
        "x_sigma": torch.from_numpy(stats["x_sigma"]),
        "y_mu": torch.from_numpy(stats["y_mu"]),
        "y_sigma": torch.from_numpy(stats["y_sigma"]),
        "log_normalize": stats["log_normalize"],
        "log_inputs": stats["log_inputs"],
        "x_train_min": torch.from_numpy(x_tr.min(axis=0)),
        "x_train_max": torch.from_numpy(x_tr.max(axis=0)),
        "y_linthresh": (torch.from_numpy(stats["y_linthresh"])
                        if stats["y_linthresh"] is not None else None),
        "scale_expressions": list(scale_expressions),
    }
    if clamp:
        ckpt["y_train_norm_min"] = torch.from_numpy(np.asarray(stats["y_train_norm_min"]))
        ckpt["y_train_norm_max"] = torch.from_numpy(np.asarray(stats["y_train_norm_max"]))
    return ckpt


def _manual_chain(ckpt, x_raw):
    """eval.py's prediction block as it stood before `predict` replaced it."""
    model = util.load_model(ckpt)
    y_lin = ckpt.get("y_linthresh")
    x_norm = util.standardize_emulator_inputs(x_raw, ckpt)
    with torch.no_grad():
        y_norm = model(torch.from_numpy(x_norm)).cpu().numpy()
    return util.decode_and_unscale(
        y_norm,
        ckpt["y_mu"].cpu().numpy(),
        ckpt["y_sigma"].cpu().numpy(),
        ckpt["target_names"],
        log_normalize=ckpt.get("log_normalize", False),
        y_linthresh=y_lin.cpu().numpy() if y_lin is not None else None,
        scale_expressions=ckpt.get("scale_expressions") or [],
        x_raw=x_raw,
        param_names=ckpt["param_names"],
    )


CASES = {
    "plain": dict(),
    "log_inputs": dict(log_inputs=["N_tracers"], log_normalize=True),
    "scale_expressions": dict(scale_expressions=["sigma_*:hrdrag"]),
    "all_unclamped": dict(log_inputs=["N_tracers"], log_normalize=True,
                          scale_expressions=["sigma_*:hrdrag"], clamp=False),
}


@pytest.mark.parametrize("case", list(CASES))
def test_predict_equals_manual_chain_bit_for_bit(case):
    ckpt = _ckpt(**CASES[case])
    x_raw, _ = _data(2, 64)
    want = np.asarray(_manual_chain(ckpt, x_raw))
    # A fresh draw can land just past the training draw's extremes; that is the
    # warning's business, tested below, not this test's.
    got = util.predict(ckpt, x_raw, warn_outside_box=False)
    assert list(got) == TARGETS
    np.testing.assert_array_equal(np.stack([got[t] for t in TARGETS], axis=-1), want)
    assert np.all(np.isfinite(want))


def test_scale_expressions_are_inverted():
    """sigma_*:hrdrag divides by hrdrag: a scaled and an unscaled checkpoint with
    the same net differ by exactly that factor on the sigmas, not on rho."""
    plain, scaled = _ckpt(), _ckpt(scale_expressions=["sigma_*:hrdrag"])
    x_raw, _ = _data(2, 16)
    a, b = util.predict(plain, x_raw), util.predict(scaled, x_raw)
    hrdrag = x_raw[:, 2].astype(np.float64)
    np.testing.assert_allclose(b["sigma_DH_over_rd"], a["sigma_DH_over_rd"] / hrdrag, rtol=1e-12)
    np.testing.assert_array_equal(b["rho_DH_DM"], a["rho_DH_DM"])


def test_dict_inputs_broadcast_and_match_array_inputs():
    ckpt = _ckpt(log_inputs=["N_tracers"], log_normalize=True)
    N = np.array([1e4, 1e5, 1e6])
    x_raw = np.column_stack([N, np.full(3, 0.3), np.full(3, 100.0)])
    got = util.predict(ckpt, {"N_tracers": N, "Om": 0.3, "hrdrag": 100.0, "unused": 1.0})
    want = util.predict(ckpt, x_raw)
    for t in TARGETS:
        assert got[t].shape == (3,)
        np.testing.assert_array_equal(got[t], want[t])
    one = util.predict(ckpt, {"N_tracers": 1e5, "Om": 0.3, "hrdrag": 100.0})
    assert one["rho_DH_DM"].shape == ()
    assert one["rho_DH_DM"] == want["rho_DH_DM"][1]
    grid = util.predict(ckpt, {"N_tracers": N[:, None], "Om": [0.2, 0.3], "hrdrag": 100.0})
    assert grid["sigma_DH_over_rd"].shape == (3, 2)
    np.testing.assert_array_equal(grid["sigma_DH_over_rd"][:, 1], want["sigma_DH_over_rd"])


def test_path_input(tmp_path):
    ckpt = _ckpt(scale_expressions=["sigma_*:hrdrag"])
    path = tmp_path / "model.pt"
    torch.save(ckpt, path)
    x_raw, _ = _data(2, 8)
    a, b = util.predict(path, x_raw), util.predict(ckpt, x_raw)
    for t in TARGETS:
        np.testing.assert_array_equal(a[t], b[t])


def test_warns_outside_training_box_without_clamping():
    ckpt = _ckpt()
    lo = ckpt["x_train_min"].numpy()
    inside = {"N_tracers": 2 * float(lo[0]), "Om": 0.5, "hrdrag": 100.0}
    outside = {**inside, "N_tracers": 0.5 * float(lo[0])}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        util.predict(ckpt, inside)
        quiet = util.predict(ckpt, outside, warn_outside_box=False)
    with pytest.warns(util.EmulatorExtrapolationWarning, match="N_tracers"):
        loud = util.predict(ckpt, outside)
    np.testing.assert_array_equal(loud["sigma_DH_over_rd"], quiet["sigma_DH_over_rd"])
    want = _manual_chain(ckpt, np.array([[outside[p] for p in PARAMS]], dtype=np.float32))
    np.testing.assert_array_equal(loud["sigma_DH_over_rd"], want[0, 0])


def test_rejects_missing_params_and_wrong_width():
    ckpt = _ckpt()
    with pytest.raises(KeyError, match="hrdrag"):
        util.predict(ckpt, {"N_tracers": 1e5, "Om": 0.3})
    with pytest.raises(ValueError, match="last axis"):
        util.predict(ckpt, np.ones((4, 2)))
