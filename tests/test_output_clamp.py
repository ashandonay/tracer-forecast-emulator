"""util.load_model clamps a network's normalized output to its training labels' range.

A trained network can be unstable somewhere in its input box: its raw output grows
without bound there, and the exponential label decode turns that into inf or a
1e15-scale sigma. train.py records the normalized training labels' range
(y_train_norm_min/max); load_model wraps the network so its output stays within
that range plus OUTPUT_CLAMP_MARGIN. Checkpoints without the range load unclamped.
"""
import ast
from pathlib import Path

import numpy as np
import torch

from tracer_forecast_emulator import util

_PKG = Path(util.__file__).resolve().parent


def _ckpt(**extra):
    net = util.build_model(analysis="bao", architecture="resnet", in_dim=3, out_dim=2,
                           width=8, n_blocks=1, expand=2, dropout=0.0)
    with torch.no_grad():  # a network whose output is huge for large inputs
        for p in net.parameters():
            p.fill_(1.0)
    return {"model_kwargs": {"width": 8, "n_blocks": 1, "expand": 2, "dropout": 0.0},
            "analysis": "bao", "architecture": "resnet",
            "param_names": ["a", "b", "c"], "target_names": ["sigma_x", "sigma_y"],
            "state_dict": net.state_dict(), **extra}


def test_output_stays_within_the_training_range_plus_margin():
    lo, hi = torch.tensor([-2.0, -1.0]), torch.tensor([3.0, 1.0])
    model = util.load_model(_ckpt(y_train_norm_min=lo, y_train_norm_max=hi))
    with torch.no_grad():
        out = model(torch.full((4, 3), 1e6))
    m = util.OUTPUT_CLAMP_MARGIN
    assert torch.isfinite(out).all()
    assert (out <= hi + m * (hi - lo) + 1e-6).all()
    assert (out >= lo - m * (hi - lo) - 1e-6).all()


def test_in_range_outputs_are_untouched():
    plain = util.load_model(_ckpt())
    x = torch.zeros(5, 3)
    with torch.no_grad():
        ref = plain(x)
    wide = util.load_model(_ckpt(y_train_norm_min=ref.min(0).values - 1,
                                 y_train_norm_max=ref.max(0).values + 1))
    with torch.no_grad():
        assert torch.equal(wide(x), ref)


def test_checkpoints_without_the_range_load_unclamped():
    model = util.load_model(_ckpt())
    assert not isinstance(model, util.OutputClamp)
    assert util.output_clamp_bounds({}) is None


def test_bounds_are_buffers_so_they_follow_the_model():
    model = util.load_model(_ckpt(y_train_norm_min=np.array([-1.0, -1.0]),
                                  y_train_norm_max=np.array([1.0, 1.0])))
    assert isinstance(model, util.OutputClamp)
    names = {n for n, _ in model.named_buffers()}
    assert {"lo", "hi"} <= names  # buffers move with .to(device)


def test_train_payload_records_the_label_range():
    tree = ast.parse((_PKG / "train.py").read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "_make_payload")
    keys = {k.value for n in ast.walk(fn) if isinstance(n, ast.Dict)
            for k in n.keys if isinstance(k, ast.Constant)}
    assert {"y_train_norm_min", "y_train_norm_max"} <= keys
