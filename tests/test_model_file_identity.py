"""Every model file declares what it is (`kind`) and how its outputs apply (`output`).

bedcosmo loads tracer-forecast-emulator's files by these keys. Networks written by
train.py carry kind="network", output="absolute"; bao/lya.py's table carries
kind="table", output="ratio_to_nominal". Checkpoints from before the keys existed
have neither and must keep reading as absolute networks.
"""
import ast
from pathlib import Path

import pytest

from tracer_forecast_emulator import util

_REPO = Path(__file__).resolve().parents[1]


def test_vocabulary():
    assert util.NETWORK_CHECKPOINT_IDENTITY == {"kind": "network", "output": "absolute"}
    assert set(util.NETWORK_CHECKPOINT_IDENTITY.values()) <= set(util.MODEL_KINDS + util.MODEL_OUTPUTS)


def test_checkpoint_output_reads_the_key_and_defaults_old_files_to_absolute():
    assert util.checkpoint_output({}) == "absolute"
    assert util.checkpoint_output({"output": "ratio_to_nominal"}) == "ratio_to_nominal"
    with pytest.raises(ValueError, match="unknown model output"):
        util.checkpoint_output({"output": "relative"})


def test_train_payload_carries_the_network_identity():
    """train.py's checkpoint dict (_make_payload) unpacks NETWORK_CHECKPOINT_IDENTITY.

    The payload is built inside main(), so this checks the source rather than
    running a training job.
    """
    tree = ast.parse((_REPO / "train.py").read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == "_make_payload")
    payloads = [n for n in ast.walk(fn) if isinstance(n, ast.Dict)]
    assert any(k is None and isinstance(v, ast.Name) and v.id == "NETWORK_CHECKPOINT_IDENTITY"
               for d in payloads for k, v in zip(d.keys, d.values))


def test_lya_table_uses_the_shared_vocabulary():
    from tracer_forecast_emulator.bao import lya

    assert lya.TABLE_KIND in util.MODEL_KINDS
    assert "ratio_to_nominal" in util.MODEL_OUTPUTS
