"""
Emulator network architectures, shared by every analysis, and the registry that
names them.

bao and shapefit train the same network, so it is defined once, here. A YAML
entry's `architecture: <name>` is looked up in ARCHITECTURE_REGISTRY below; its
`model:` block is that class's constructor kwargs. So a new width or depth is a
YAML edit only, never an edit here.

Add a class only when the architecture is structurally new (a new block type, a
normalization). The search sandbox, autoresearch/model.py, keeps its classes
identical to these, so promotion is a copy: copy the class in, give it a name in
ARCHITECTURE_REGISTRY for each analysis that may use it, and point the YAML
entry's `architecture:` at that name.
"""
from typing import Dict, Type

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
    """SiLU residual MLP. The shape comes from model_config.yaml, with no default:
    the analyses need very different ones (bao 24,6; shapefit 32,13).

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
        width: int,
        n_blocks: int,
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


# analysis -> architecture name -> class. The name is what a YAML entry's
# `architecture:` and a checkpoint's ckpt["architecture"] hold; an analysis may
# only build the architectures listed under it.
ARCHITECTURE_REGISTRY: Dict[str, Dict[str, Type[nn.Module]]] = {
    "bao": {"resnet": ResNetRegressor},
    "shapefit": {"resnet": ResNetRegressor},
}
