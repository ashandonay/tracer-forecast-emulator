"""
Sandbox model definition for the autoresearch search loop.

This is the SINGLE place to edit architecture while searching (screen.py and
validate.py both import from here). It is kept identical in class name and
signature to ``architectures.py`` so that, once a search settles on the best
architecture, promoting it is a clean copy of this definition into
``architectures.py`` (+ a registry entry there if the structure is new).
See program.md for the promotion workflow.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.0, expand: int = 4,
                 norm: str = "none"):
        super().__init__()
        self.norm = nn.LayerNorm(width) if norm == "layer" else nn.Identity()
        self.fc1 = nn.Linear(width, width * expand)
        self.fc2 = nn.Linear(width * expand, width)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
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
    norm      'none' (default) or 'layer': pre-norm LayerNorm on each block's input.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        width: int,
        n_blocks: int,
        dropout: float = 0.0,
        expand: int = 4,
        norm: str = "none",
    ):
        super().__init__()
        self.proj_in = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList(
            [_ResBlock(width, dropout, expand, norm) for _ in range(n_blocks)]
        )
        self.proj_out = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.proj_in(x))
        for block in self.blocks:
            x = block(x)
        return self.proj_out(x)
