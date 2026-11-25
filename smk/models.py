"""Vision models: a shared encoder with one output head per target (multi-head).

    M0  ConstantBaseline   no image: majority class / mean value per head (fitted on train)
    M1  SmallCNN, n_stack=1    one frame (3 x 56 x 128)
    M2  SmallCNN, n_stack=4    four consecutive frames stacked on channels (12 x 56 x 128)

Every model returns a dict ``{head_name: tensor}``: logits (B, n_classes) for class heads and
raw values (B,) for binary (logit) and regression heads. See ``HEADS`` and smk/training.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from smk.dataset import HORIZONS, IGNORE, STEER_CLASSES, TURN_CLASSES, Run


@dataclass(frozen=True)
class Head:
    """One prediction target.

    ``kind`` is 'class' (cross-entropy), 'binary' (BCE on a logit) or 'regression' (smooth L1).
    ``weight`` scales its loss in the total. ``balanced`` compensates class imbalance in the loss:
    inverse-frequency class weights for class heads, ``pos_weight`` (negatives / positives) for
    binary heads (see smk.training.make_balancing).
    """
    name: str
    kind: str
    n_classes: int = 1
    weight: float = 1.0
    balanced: bool = False


HEADS: tuple[Head, ...] = (
    *(Head(f"turn_class_{d}", "class", len(TURN_CLASSES), balanced=True) for d in HORIZONS),
    *(Head(f"turn_ahead_{d}", "regression") for d in HORIZONS),
    Head("turn_warning", "binary"),
    Head("wrong_way", "binary", weight=0.5, balanced=True),      # ~3 % positives in training
    Head("road_margin", "regression", weight=0.2),
    Head("act_steer", "class", len(STEER_CLASSES), weight=0.2, balanced=True),
)
MAIN_HEAD = "turn_class_16"        # headline metric and model selection


def conv_block(c_in: int, c_out: int, kernel: int) -> nn.Sequential:
    """Conv (stride 2, halves height and width) -> BatchNorm -> ReLU."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, kernel, stride=2, padding=kernel // 2, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class MultiHead(nn.Module):
    """Linear output layers on a shared feature vector."""

    def __init__(self, in_features: int, heads=HEADS):
        super().__init__()
        self.heads = {h.name: h for h in heads}
        self.layers = nn.ModuleDict({h.name: nn.Linear(in_features, h.n_classes) for h in heads})

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {}
        for name, layer in self.layers.items():
            y = layer(features)
            out[name] = y if self.heads[name].kind == "class" else y.squeeze(-1)
        return out


class SmallCNN(nn.Module):
    """Four stride-2 conv blocks (56 x 128 -> 4 x 8), global average pooling, dropout, heads.

    ``n_stack`` frames are stacked on the channel axis (oldest first), so M1 and M2 differ only
    in the first layer.
    """

    def __init__(self, n_stack: int = 1, width: int = 32, dropout: float = 0.2, heads=HEADS):
        super().__init__()
        self.n_stack = n_stack
        self.encoder = nn.Sequential(
            conv_block(3 * n_stack, width, 5),
            conv_block(width, 2 * width, 3),
            conv_block(2 * width, 4 * width, 3),
            conv_block(4 * width, 4 * width, 3),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
        )
        self.head = MultiHead(4 * width, heads)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(self.encoder(x))


class ConstantBaseline(nn.Module):
    """M0: ignores the image. Predicts the training majority class for class heads, the
    training mean for regression heads and the majority value for binary heads."""

    def __init__(self, train_runs: list[Run], heads=HEADS):
        super().__init__()
        self.heads = heads
        for h in heads:
            y = np.concatenate([r.targets[h.name][r.valid] for r in train_runs])
            if h.kind == "class":
                counts = np.bincount(y[y != IGNORE], minlength=h.n_classes)
                value = torch.full((h.n_classes,), -10.0)
                value[int(counts.argmax())] = 10.0           # logits: majority class wins
            elif h.kind == "binary":
                p = float(np.nanmean(y))
                value = torch.tensor(10.0 if p >= 0.5 else -10.0)
            else:
                value = torch.tensor(float(np.nanmean(y)))
            self.register_buffer(f"const_{h.name}", value)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {}
        for h in self.heads:
            shape = (x.shape[0], h.n_classes) if h.kind == "class" else (x.shape[0],)
            out[h.name] = getattr(self, f"const_{h.name}").expand(shape).clone()
        return out


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
