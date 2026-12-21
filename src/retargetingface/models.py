"""The shared expression projector and target-specific inference networks."""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

DIMENSIONS = {"flame": 55, "arkit": 51, "gnm": 383, "mhr": 72}


class ExpressionProjector(nn.Module):
    """Map a neutral-referenced DINOv3 feature to a unit-length expression code."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(768))
        self.register_buffer("feature_std", torch.ones(768))
        self.projection = nn.Sequential(
            nn.Linear(768, 512), nn.GELU(), nn.Linear(512, 128)
        )

    def forward(self, residual: Tensor) -> Tensor:
        features = (residual - self.feature_mean) / self.feature_std
        return F.normalize(self.projection(features), dim=-1)


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.network(x)


class _Trunk(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.input = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, width), nn.GELU())
        self.blocks = nn.Sequential(*[_ResidualBlock(width, dropout) for _ in range(3)])
        self.output_norm = nn.LayerNorm(width)

    def forward(self, code: Tensor) -> Tensor:
        return self.output_norm(self.blocks(self.input(code)))


class RigPredictor(nn.Module):
    """Decode a shared expression code into the selected rig's control units."""

    def __init__(self, target: str) -> None:
        super().__init__()
        self.target = target
        dim = DIMENSIONS[target]
        width = 1024 if target == "mhr" else 512
        dropout = {"gnm": 0.2, "mhr": 0.1}.get(target, 0.05)
        self.trunk = _Trunk(width, dropout)
        self.output = nn.Linear(width, dim - 33 if target == "gnm" else dim)
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))
        if target != "flame":
            self.register_buffer("effective_mask", torch.ones(dim, dtype=torch.bool))
        if target in {"gnm", "mhr"}:
            self.register_buffer("input_mean", torch.zeros(128))
            self.register_buffer("input_std", torch.ones(128))
        if target == "gnm":
            self.tail = nn.Sequential(
                nn.LayerNorm(128),
                nn.Linear(128, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 128),
                nn.GELU(),
                nn.Linear(128, 33),
            )

    def forward(self, code: Tensor) -> Tensor:
        if self.target in {"gnm", "mhr"}:
            code = (code - self.input_mean) / self.input_std
        raw = self.output(self.trunk(code))
        if self.target == "flame":
            # SMIRK55 treats the two eyelid controls as logits.
            face = raw[:, :53] * self.std[:53] + self.mean[:53]
            return torch.cat((face, raw[:, 53:].sigmoid()), dim=-1)
        if self.target == "gnm":
            raw = torch.cat((raw, self.tail(code)), dim=-1)
        controls = raw * self.std + self.mean
        if self.target == "arkit":
            return torch.where(self.effective_mask, controls.clamp(0, 1), 0.0)
        controls = torch.where(self.effective_mask, controls, self.mean)
        return controls.clamp(0, 2) if self.target == "mhr" else controls
