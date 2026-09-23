"""
Production BAO emulator architecture(s). This is the promotion target for the
autoresearch search loop (see autoresearch/program.md): the winning architecture
is copied here from autoresearch/model.py.

Per-config *hyperparameters* (width/n_blocks/expand/schedule) live in
model_config.yaml, keyed by config — most configs reuse ResNetRegressor with
different widths/depths, so this file does NOT change for them. Add a new class
here ONLY when the architecture is structurally new (e.g. a new block type or
normalization); then register it in util.py:ARCHITECTURE_REGISTRY["bao"] under a
name and reference it from a model_config.yaml entry via `architecture: <name>`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.0, expand: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(width, width * expand)
        self.fc2 = nn.Linear(width * expand, width)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = self.drop(h)
        h = self.fc2(h)
        return x + h


class ResNetRegressor(nn.Module):
    """SiLU residual MLP; the shape comes from model_config.yaml.

    width     size of the residual stream carried from block to block. NOT the width
              of the hidden layers: those are `width * expand`.
    n_blocks  number of residual blocks. Each is two Linear layers around one
              nonlinearity, so 6 blocks is 14 Linear layers once proj_in/proj_out
              are counted -- "depth" would be ambiguous, hence the name.
    expand    each block widens the stream by this factor for its nonlinearity
              (an inverted residual: 24 -> 96 -> 24 at width 24, expand 4).
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        width: int = 24,
        n_blocks: int = 6,
        dropout: float = 0.0,
        expand: int = 4,
    ):
        super().__init__()
        self.proj_in = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(
            [_ResBlock(width, dropout, expand) for _ in range(n_blocks)]
        )
        self.proj_out = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.proj_in(x))
        for block in self.blocks:
            x = block(x)
        return self.proj_out(x)
