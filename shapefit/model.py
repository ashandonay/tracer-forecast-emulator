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


class base_regressor(nn.Module):
    """ResNet-style regressor with SiLU activation, no LayerNorm, no polynomial features.
    Same net as bao/model.py:ResNetRegressor -- see its docstring for what
    width / n_blocks / expand mean.

    Best config from autoresearch (shapefit/covar/v3/LRG2):
    width=32, n_blocks=13, expand=4, dropout=0.0,
    10 cosine warm restarts, test_mse=0.000255, ~110K params.
    """

    def __init__(self, in_dim: int, out_dim: int, width: int = 32,
                 n_blocks: int = 13, dropout: float = 0.0, expand: int = 4):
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
