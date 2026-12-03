"""The per-row sample source (`from_cosmo_samples`) survives scaling and is plotted.

Generation records per row whether its cosmology came from the cosmology-sample
file or the uniform draw over the prior box. `scale_data.py` must carry it into
the scaled copy, and `visualize_training_data --sample-source` plots it when a
split has it and skips a split without it.
"""

import os

import numpy as np

from tracer_forecast_emulator import scale_data
from tracer_forecast_emulator.plotting import visualize_training_data as vtd


def _write(d, x, flag=None, split="test"):
    os.makedirs(d, exist_ok=True)
    extra = {} if flag is None else {"from_cosmo_samples": flag}
    y = (x[:, 1:2] / x[:, 2:3]).astype(np.float64)
    np.savez(os.path.join(d, f"BGS_{split}.npz"), x=x, y=y,
             param_names=np.array(["N_tracers", "Om", "hrdrag"]),
             target_names=np.array(["sigma_DV_over_rd"]), **extra)


def _rows(n=40):
    rng = np.random.default_rng(0)
    return np.c_[rng.uniform(1e3, 1e6, n), rng.uniform(0.1, 0.9, n),
                 rng.uniform(10, 1000, n)].astype(np.float32)


def test_scale_data_carries_sample_source(tmp_path):
    x = _rows()
    flag = (np.arange(len(x)) % 5 != 0).astype(float)
    _write(tmp_path / "v1", x, flag)
    out = scale_data.scale_dataset(str(tmp_path / "v1"), ["sigma_*:hrdrag"])
    a = np.load(os.path.join(out, "BGS_test.npz"))
    np.testing.assert_array_equal(a["from_cosmo_samples"], flag)
    np.testing.assert_array_equal(a["x"], x)


def test_sample_source_figure_written_or_skipped(tmp_path):
    x = _rows()
    _write(tmp_path / "with", x, (np.arange(len(x)) % 5 != 0).astype(float))
    _write(tmp_path / "without", x)
    got = vtd.plot_training_data(str(tmp_path / "with"), split="test", sample_source=True)
    assert any(p.endswith("BGS_sample_source.png") and os.path.exists(p) for p in got)
    got = vtd.plot_training_data(str(tmp_path / "without"), split="test", sample_source=True)
    assert not any(p.endswith("BGS_sample_source.png") for p in got)
