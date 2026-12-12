"""scale_data.py --sigma-cap: the label cap for near-non-detection rows.

Per row, s = max_j sigma_j * sqrt(N / N_ref) over the sigma_* targets; rows with
s > cap have every sigma_* target multiplied by cap / s. What must hold:

  * a capped row's largest sigma lands exactly on the cap, its sigma ratios and
    its rho are unchanged, and uncapped rows are untouched;
  * the cap is applied in physical units, so capping then scaling by hrdrag gives
    the same physical labels whatever the scale expressions are;
  * scale_info.json records it, util.load_sigma_cap reads it back, and the output
    directory is named <dir>_<suffix>_scaled_cap<value>.
"""
import json

import numpy as np
import pytest

from tracer_forecast_emulator import scale_data, util

PARAMS = ["N_tracers", "Om", "hrdrag"]
TARGETS = ["sigma_DH_over_rd", "sigma_DM_over_rd", "rho_DH_DM"]
N_REF = 1.0e5


def _rows():
    x = np.array([[1e5, 0.3, 100.0],    # s = 50  -> untouched
                  [1e5, 0.05, 100.0],   # s = 400 -> capped, DH the max
                  [4e5, 0.9, 50.0],     # s = 2 * 300 = 600 -> capped, DM the max
                  [1e3, 0.3, 100.0]])   # s = 0.1 * 900 = 90 -> untouched
    y = np.array([[50.0, 20.0, -0.4],
                  [400.0, 100.0, -0.5],
                  [100.0, 300.0, -0.45],
                  [900.0, 10.0, -0.4]])
    return x, y


def test_capped_rows_land_on_the_cap_and_keep_their_ratios():
    x, y = _rows()
    yc, capped = scale_data.cap_sigma_labels(y, x, PARAMS, TARGETS, 100.0, N_REF)
    assert capped.tolist() == [False, True, True, False]
    s = yc[:, :2].max(axis=1) * np.sqrt(x[:, 0] / N_REF)
    np.testing.assert_allclose(s[capped], 100.0)
    np.testing.assert_allclose(yc[capped, 0] / yc[capped, 1], y[capped, 0] / y[capped, 1])
    np.testing.assert_array_equal(yc[~capped], y[~capped])
    np.testing.assert_array_equal(yc[:, 2], y[:, 2])   # rho untouched
    np.testing.assert_array_equal(y, _rows()[1])        # input not modified


def test_cap_needs_n_tracers_and_sigma_targets():
    x, y = _rows()
    with pytest.raises(KeyError):
        scale_data.cap_sigma_labels(y, x, ["n", "Om", "hrdrag"], TARGETS, 100.0, N_REF)
    with pytest.raises(ValueError):
        scale_data.cap_sigma_labels(y, x, PARAMS, ["a", "b", "rho"], 100.0, N_REF)


def _write(tmp_path, monkeypatch):
    src = tmp_path / "v1"
    src.mkdir()
    x, y = _rows()
    for split in ("train", "test"):
        np.savez(src / f"LRG3_ELG1_{split}.npz", x=x, y=y,
                 param_names=np.array(PARAMS), target_names=np.array(TARGETS),
                 from_cosmo_samples=np.zeros(len(x)))
    monkeypatch.setattr(util, "ntracers", lambda tracer, release="dr1": N_REF)
    return src


def test_dataset_cap_is_applied_before_scaling_and_recorded(tmp_path, monkeypatch):
    src = _write(tmp_path, monkeypatch)
    out = scale_data.scale_dataset(str(src), ["sigma_*:hrdrag"], sigma_cap=100.0)
    assert out.endswith("v1_sigma_hrdrag_scaled_cap100")

    d = np.load(f"{out}/LRG3_ELG1_train.npz")
    x, y = _rows()
    phys = util.unscale_targets(d["y"], ["sigma_*:hrdrag"], d["x"], PARAMS, TARGETS)
    expect, _ = scale_data.cap_sigma_labels(y, x, PARAMS, TARGETS, 100.0, N_REF)
    np.testing.assert_allclose(phys, expect)
    np.testing.assert_array_equal(d["from_cosmo_samples"], np.zeros(len(x)))

    info = json.load(open(f"{out}/scale_info.json"))
    assert info["scale_expressions"] == ["sigma_*:hrdrag"]
    assert info["sigma_cap"]["value"] == 100.0
    assert info["sigma_cap"]["n_ref"] == {"LRG3_ELG1": N_REF}
    assert info["sigma_cap"]["capped_rows"] == {"LRG3_ELG1_train": 2, "LRG3_ELG1_test": 2}

    loaded = util.load_sigma_cap(out)
    assert loaded["value"] == 100.0 and loaded["n_ref"] == {"LRG3_ELG1": N_REF}
    assert util.load_scale_expressions(out) == ["sigma_*:hrdrag"]


def test_cap_without_expressions(tmp_path, monkeypatch):
    src = _write(tmp_path, monkeypatch)
    out = scale_data.scale_dataset(str(src), [], sigma_cap=100.0)
    assert out.endswith("v1_cap100")
    d = np.load(f"{out}/LRG3_ELG1_test.npz")
    x, y = _rows()
    expect, _ = scale_data.cap_sigma_labels(y, x, PARAMS, TARGETS, 100.0, N_REF)
    np.testing.assert_allclose(d["y"], expect)
    assert [str(p) for p in d["param_names"]] == PARAMS
    assert util.load_scale_expressions(out) == []


def test_uncapped_dataset_has_no_cap(tmp_path, monkeypatch):
    src = _write(tmp_path, monkeypatch)
    out = scale_data.scale_dataset(str(src), ["sigma_*:hrdrag"])
    assert out.endswith("v1_sigma_hrdrag_scaled")
    assert util.load_sigma_cap(out) is None
    with pytest.raises(ValueError):
        scale_data.scale_dataset(str(src), [])
