"""eval's sampling figure needs each test row's sample source (`from_cosmo_samples`).

Generation records it per row. `scale_data.py` must carry it into the scaled
copy, and eval must find it either there or, for a scaled copy made without it,
in the unscaled source beside it -- and must refuse a source whose rows differ.
"""

import json
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")

from tracer_forecast_emulator import eval as ev  # noqa: E402
from tracer_forecast_emulator import scale_data  # noqa: E402


def _write(d, x, flag=None):
    os.makedirs(d, exist_ok=True)
    extra = {} if flag is None else {"from_cosmo_samples": flag}
    np.savez(os.path.join(d, "BGS_test.npz"), x=x, y=np.ones((len(x), 1)),
             param_names=np.array(["N_tracers", "Om", "hrdrag"]),
             target_names=np.array(["sigma_DV_over_rd"]), **extra)


def _rows(n=8):
    rng = np.random.default_rng(0)
    return np.c_[rng.uniform(1e3, 1e6, n), rng.uniform(0.1, 0.9, n),
                 rng.uniform(50, 500, n)].astype(np.float32)


def test_scale_data_carries_sample_source(tmp_path):
    x, flag = _rows(), np.array([1, 0, 1, 1, 0, 1, 1, 1], float)
    _write(tmp_path / "v1", x, flag)
    out = scale_data.scale_dataset(str(tmp_path / "v1"), ["sigma_*:hrdrag"])
    a = np.load(os.path.join(out, "BGS_test.npz"))
    np.testing.assert_array_equal(a["from_cosmo_samples"], flag)
    np.testing.assert_array_equal(ev._sample_source(out, "BGS", x), flag.astype(bool))


def test_falls_back_to_unscaled_sibling(tmp_path):
    x, flag = _rows(), np.array([0, 0, 1, 1, 0, 1, 1, 1], float)
    _write(tmp_path / "v1", x, flag)
    scaled = tmp_path / "v1_sigma_hrdrag_scaled"
    _write(scaled, x)  # a scaled copy made without the flag
    # scale_info points at a path that no longer exists; the sibling of that name is used.
    with open(scaled / "scale_info.json", "w") as f:
        json.dump({"scale_expressions": ["sigma_*:hrdrag"], "source_dir": "/gone/v1"}, f)
    np.testing.assert_array_equal(ev._sample_source(str(scaled), "BGS", x), flag.astype(bool))


def test_rejects_source_with_other_rows(tmp_path):
    x = _rows()
    _write(tmp_path / "v1", x[::-1].copy(), np.ones(len(x)))
    scaled = tmp_path / "v1_scaled"
    _write(scaled, x)
    with open(scaled / "scale_info.json", "w") as f:
        json.dump({"scale_expressions": [], "source_dir": str(tmp_path / "v1")}, f)
    assert ev._sample_source(str(scaled), "BGS", x) is None


def test_sampling_figure_writes(tmp_path):
    x = _rows(40)
    y = (1.0 / x[:, 2:3]) * x[:, 1:2]
    flag = np.arange(40) % 5 != 0
    ev._sampling_figure(str(tmp_path), "t", x, ["N_tracers", "Om", "hrdrag"], y,
                        ["sigma_DV_over_rd"], flag, "who", "src")
    assert (tmp_path / "eval_sampling_t.png").exists()
