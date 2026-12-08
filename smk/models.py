"""Vision models: a shared encoder with one output head per target (multi-head).

    M0  ConstantBaseline   no image: majority class / mean value per head (fitted on train)
    M1  SmallCNN, n_stack=1    one frame (3 x 56 x 128)
    M2  SmallCNN, n_stack=4    four consecutive frames stacked on channels (12 x 56 x 128)
    M3  RecurrentCNN           the M1 encoder on each of n_stack frames, then a GRU over time
    M4  PretrainedEncoder      frozen ImageNet encoder (ResNet-18 / MobileNetV3) + trained heads

Every model returns a dict ``{head_name: tensor}``: logits (B, n_classes) for class heads and
raw values (B,) for binary (logit) and regression heads. See ``HEADS`` and smk/training.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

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
    Head("steer_to_line_8", "regression"),      # bearing to the line 8 tiles ahead: guidance NUDGE / BACK
    Head("act_steer", "class", len(STEER_CLASSES), weight=0.2, balanced=True),
)
MAIN_HEAD = "turn_class_16"        # headline metric and model selection



def head_layout(heads=HEADS) -> list[tuple[str, str, int]]:
    """What a saved model needs to rebuild its output layers: (name, kind, n_classes) per head."""
    return [(h.name, h.kind, h.n_classes) for h in heads]


def heads_from_layout(layout) -> tuple[Head, ...]:
    return tuple(Head(name, kind, n_classes) for name, kind, n_classes in layout)


def heads_in_state_dict(state: dict) -> tuple[Head, ...]:
    """The ``HEADS`` whose output layer is in ``state``: the heads of a checkpoint saved before
    checkpoints stored their layout, so it still loads after a head is added to ``HEADS``."""
    return tuple(h for h in HEADS if any(key.endswith(f"layers.{h.name}.weight") for key in state))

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


def cnn_encoder(c_in: int, width: int, dropout: float) -> nn.Sequential:
    """Four stride-2 conv blocks (56 x 128 -> 4 x 8), global average pooling, dropout.
    Output: (B, 4 * width) features."""
    return nn.Sequential(
        conv_block(c_in, width, 5),
        conv_block(width, 2 * width, 3),
        conv_block(2 * width, 4 * width, 3),
        conv_block(4 * width, 4 * width, 3),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(dropout),
    )


class SmallCNN(nn.Module):
    """Four stride-2 conv blocks (56 x 128 -> 4 x 8), global average pooling, dropout, heads.

    ``n_stack`` frames are stacked on the channel axis (oldest first), so M1 and M2 differ only
    in the first layer.
    """

    def __init__(self, n_stack: int = 1, width: int = 32, dropout: float = 0.2, heads=HEADS):
        super().__init__()
        self.n_stack = n_stack
        self.encoder = cnn_encoder(3 * n_stack, width, dropout)
        self.head = MultiHead(4 * width, heads)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(self.encoder(x))


def split_frames(x: torch.Tensor, n_stack: int) -> torch.Tensor:
    """(B, n_stack * 3, H, W) channel-stacked frames -> (B * n_stack, 3, H, W), oldest first."""
    b, _, h, w = x.shape
    return x.reshape(b * n_stack, 3, h, w)


class RecurrentCNN(nn.Module):
    """M3: the same small CNN encodes each of the ``n_stack`` frames separately (shared weights),
    a GRU reads the sequence of frame features, its last hidden state feeds the heads.

    Unlike M2, which mixes the frames in its first layer, the GRU can use a longer history
    (e.g. 8 frames = 0.5 s at 15 Hz) at the cost of ``n_stack`` encoder passes per sample.
    """

    def __init__(self, n_stack: int = 8, width: int = 32, dropout: float = 0.2, hidden: int = 128,
                 heads=HEADS):
        super().__init__()
        self.n_stack = n_stack
        self.encoder = cnn_encoder(3, width, dropout)
        self.gru = nn.GRU(4 * width, hidden, batch_first=True)
        self.head = MultiHead(hidden, heads)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b = x.shape[0]
        features = self.encoder(split_frames(x, self.n_stack)).reshape(b, self.n_stack, -1)
        _, last = self.gru(features)               # last: (1, B, hidden)
        return self.head(last[0])


ENCODERS = ("resnet18", "mobilenet_v3_small")
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def pretrained_backbone(name: str, pretrained: bool = True) -> tuple[nn.Module, int]:
    """ImageNet encoder without its pooling and classifier -> (module returning a (B, C, h, w)
    feature map, C).

    ``pretrained=False`` builds the same architecture with random weights (tests, or loading a
    checkpoint that already contains the weights, without downloading them)."""
    from torchvision import models as tvm   # imported here: torchvision is only needed for M4

    if name == "resnet18":
        net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        return nn.Sequential(*list(net.children())[:-2]), net.fc.in_features      # drop avgpool, fc
    if name == "mobilenet_v3_small":
        net = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
        return net.features, net.classifier[0].in_features
    raise ValueError(f"unknown encoder {name!r}, expected one of {ENCODERS}")


class PretrainedEncoder(nn.Module):
    """M4: a frozen ImageNet encoder applied to each of the ``n_stack`` frames, then trained layers.

    Frames are upsampled ``upsample`` times (56 x 128 -> 112 x 256 by default, the re-rendered
    resolution) and normalised with the ImageNet statistics. The encoder stays in eval mode (its
    BatchNorm statistics are not updated) and receives no gradients. Its last feature map keeps
    its spatial layout (no global pooling): where the road is in the image tells left from right
    and the distance to the edge. A trained 1 x 1 convolution reduces it to ``reduce_channels``
    on a ``GRID`` grid, the frames are concatenated, then an MLP and the heads.
    """

    GRID = (4, 8)          # rows x columns of the reduced feature map (112 x 256 input / 32)


    def __init__(self, encoder: str = "resnet18", n_stack: int = 1, hidden: int = 128, dropout: float = 0.2,
                 upsample: int = 2, reduce_channels: int = 32, pretrained: bool = True, heads=HEADS):
        super().__init__()
        self.n_stack, self.upsample = n_stack, upsample
        self.encoder, n_channels = pretrained_backbone(encoder, pretrained)
        self.encoder.requires_grad_(False)
        self.encoder.eval()                        # also before the first train() / eval() call
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.reduce = nn.Sequential(nn.Conv2d(n_channels, reduce_channels, 1, bias=False),
                                    nn.BatchNorm2d(reduce_channels), nn.ReLU(inplace=True),
                                    nn.AdaptiveAvgPool2d(self.GRID), nn.Flatten())
        n_features = reduce_channels * self.GRID[0] * self.GRID[1]
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(n_stack * n_features, hidden),
                                 nn.ReLU(inplace=True), nn.Dropout(dropout))
        self.head = MultiHead(hidden, heads)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()                        # frozen: keep the ImageNet BatchNorm statistics
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b = x.shape[0]
        frames = split_frames(x, self.n_stack)
        if self.upsample != 1:
            frames = F.interpolate(frames, scale_factor=self.upsample, mode="bilinear", align_corners=False)
        with torch.no_grad():
            feature_map = self.encoder((frames - self.mean) / self.std)
        features = self.reduce(feature_map).reshape(b, -1)          # frames of a sample side by side
        return self.head(self.mlp(features))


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


MODELS = ("constant", "cnn", "gru", "pretrained")


def build_model(cfg, train_runs: list[Run] | None = None, pretrained: bool = True, heads=HEADS) -> nn.Module:
    """The model described by a ``smk.training.TrainConfig`` (or its saved dict values).

    ``train_runs`` is only needed for the constant baseline. ``pretrained=False`` skips the
    ImageNet download for M4, e.g. when the weights are loaded from a checkpoint afterwards.
    """
    if cfg.model == "constant":
        if train_runs is None:
            raise ValueError("the constant baseline needs the training runs")
        return ConstantBaseline(train_runs, heads)
    if cfg.model == "cnn":
        return SmallCNN(cfg.n_stack, cfg.width, cfg.dropout, heads)
    if cfg.model == "gru":
        return RecurrentCNN(cfg.n_stack, cfg.width, cfg.dropout, cfg.hidden, heads)
    if cfg.model == "pretrained":
        return PretrainedEncoder(cfg.encoder, cfg.n_stack, cfg.hidden, cfg.dropout,
                                 pretrained=pretrained, heads=heads)
    raise ValueError(f"unknown model {cfg.model!r}, expected one of {MODELS}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
