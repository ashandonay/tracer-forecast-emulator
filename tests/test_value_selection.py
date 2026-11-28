"""train.py selects mean-emulator checkpoints on the median-based 'value' error.

Value targets (the ShapeFit mean: qiso, qap, f_sigmar, m) have no sigma_, so the
'cov' and 'sigma' metrics do not apply. A few test rows with labels orders of
magnitude outside the bulk set the test MSE for every epoch, so selecting on it
keeps an arbitrary early checkpoint. The 'value' metric -- the mean over targets
of the median |pred - true| / IQR(train) -- ignores those rows.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tracer_forecast_emulator import util

_PKG = Path(util.__file__).resolve().parent
PARAMS = ["N_tracers", "omega_cdm", "omega_b", "h", "ln10A_s", "n_s"]
TARGETS = ["qiso", "qap", "f_sigmar", "m"]


def _write_split(path, n, rng, outlier=False):
    x = np.column_stack([rng.uniform(1e4, 1e6, n), rng.uniform(0.08, 0.16, n),
                         rng.uniform(0.020, 0.024, n), rng.uniform(0.6, 0.75, n),
                         rng.uniform(2.8, 3.2, n), rng.uniform(0.9, 1.0, n)])
    y = np.column_stack([1 + 2 * (x[:, 1] - 0.12), 1 - (x[:, 3] - 0.67),
                         0.4 + x[:, 4] - 3.0, 0.5 * (x[:, 5] - 0.95)])
    if outlier:
        y[0, 2] = 1e5  # one extreme f_sigmar row, as in base_w_wa mean v1
    np.savez(path, x=x, y=y, param_names=np.array(PARAMS), target_names=np.array(TARGETS))


@pytest.mark.slow  # a real train.py run, ~2 min with its end-of-run eval plots
def test_mean_targets_select_on_value(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    rng = np.random.default_rng(0)
    _write_split(data / "LRG2_train.npz", 512, rng)
    _write_split(data / "LRG2_test.npz", 128, rng, outlier=True)
    env = {**os.environ, "TFE_DATA_ROOT": str(tmp_path / "root"), "CUDA_VISIBLE_DEVICES": ""}
    out = subprocess.run(
        [sys.executable, str(_PKG / "train.py"), "--analysis", "shapefit", "--quantity", "mean",
         "--cosmo-model", "base", "--nn-model", "mean", "--data-dir", str(data),
         "--tracer-bin", "LRG2", "--epochs", "30"],
        cwd=_PKG, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    assert "selecting on 'value'" in out.stdout
    run = next((tmp_path / "root").glob("shapefit/mlruns/*/*/params/selected_on")).parent.parent
    assert (run / "params" / "selected_on").read_text() == "value"
    assert (run / "artifacts" / "value_loss.png").exists()
    # The test MSE is pinned by the outlier row, yet the saved checkpoint keeps improving.
    best = [ln for ln in out.stdout.splitlines() if ln.strip().startswith("Saved best model")]
    assert len(best) > 1
