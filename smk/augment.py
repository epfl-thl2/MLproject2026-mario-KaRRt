"""Synthetic camera degradation: makes emulator frames look like a phone filming the screen.

Used as training augmentation (``SMKDataset(camera_p=...)``, ``train.py --camera-p``) so the
model is less tied to pixel-perfect emulator frames, and to build a synthetic camera test set.
Each degraded sample gets a random subset of:

    perspective  the screen seen slightly off-axis (corners moved by up to ``max_shift``)
    blur         out-of-focus / motion (Gaussian blur)
    moire        interference between the screen pixels and the camera sensor (sinusoidal pattern)
    glare        a reflection on the screen (bright Gaussian blob)
    color        exposure / white balance (brightness, contrast, per-channel gain) and sensor noise

The same parameters are applied to every frame of a stack: the camera does not move within
0.25 s. All randomness comes from torch's RNG, so DataLoader workers draw independent samples.
"""
from __future__ import annotations

import math

import torch
from torchvision.transforms.v2 import functional as TF

EFFECTS = ("perspective", "blur", "moire", "glare", "color")


def _uniform(low: float, high: float) -> float:
    return low + (high - low) * float(torch.rand(()))


def perspective(frames: torch.Tensor, max_shift: float = 0.08) -> torch.Tensor:
    """Move each image corner by up to ``max_shift`` of the width / height (black outside)."""
    h, w = frames.shape[-2:]
    corners = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]
    moved = [[x + _uniform(-max_shift, max_shift) * w, y + _uniform(-max_shift, max_shift) * h]
             for x, y in corners]
    return TF.perspective(frames, corners, moved, fill=0.0)


def blur(frames: torch.Tensor, max_sigma: float = 1.2) -> torch.Tensor:
    sigma = _uniform(0.3, max_sigma)
    return TF.gaussian_blur(frames, kernel_size=5, sigma=sigma)


def moire(frames: torch.Tensor, max_amplitude: float = 0.08) -> torch.Tensor:
    """Add a sinusoidal pattern with a random period (3-8 px), orientation and phase."""
    h, w = frames.shape[-2:]
    period, angle, phase = _uniform(3.0, 8.0), _uniform(0.0, math.pi), _uniform(0.0, 2 * math.pi)
    y, x = torch.meshgrid(torch.arange(h, dtype=frames.dtype), torch.arange(w, dtype=frames.dtype), indexing="ij")
    wave = torch.sin(2 * math.pi * (x * math.cos(angle) + y * math.sin(angle)) / period + phase)
    return frames + _uniform(0.02, max_amplitude) * wave


def glare(frames: torch.Tensor, max_intensity: float = 0.6) -> torch.Tensor:
    """Add a bright Gaussian blob at a random position."""
    h, w = frames.shape[-2:]
    cy, cx, radius = _uniform(0, h), _uniform(0, w), _uniform(0.15, 0.4) * w
    y, x = torch.meshgrid(torch.arange(h, dtype=frames.dtype), torch.arange(w, dtype=frames.dtype), indexing="ij")
    blob = torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius ** 2))
    return frames + _uniform(0.2, max_intensity) * blob


def color(frames: torch.Tensor, max_noise: float = 0.03) -> torch.Tensor:
    """Brightness, contrast and per-channel gain changes, plus Gaussian sensor noise."""
    gain = torch.empty(1, 3, 1, 1, dtype=frames.dtype).uniform_(0.85, 1.15)
    mean = frames.mean(dim=(-3, -2, -1), keepdim=True)
    frames = (frames - mean) * _uniform(0.8, 1.2) + mean * _uniform(0.8, 1.2)
    return frames * gain + torch.randn_like(frames) * _uniform(0.0, max_noise)


def camera_degrade(frames: torch.Tensor, p_effect: float = 0.5, effects=EFFECTS) -> torch.Tensor:
    """Degrade a (S, 3, H, W) float stack in [0, 1]; each effect is applied with ``p_effect``,
    with the same parameters for all S frames. Returns a new tensor clipped to [0, 1]."""
    if frames.ndim != 4 or frames.shape[1] != 3:
        raise ValueError(f"expected a (S, 3, H, W) stack, got {tuple(frames.shape)}")
    unknown = set(effects) - set(EFFECTS)
    if unknown:
        raise ValueError(f"unknown effects {sorted(unknown)}, expected some of {EFFECTS}")
    out = frames
    for name in EFFECTS:                                 # fixed order: geometry, optics, screen, sensor
        if name in effects and torch.rand(()) < p_effect:
            out = EFFECT_FUNCTIONS[name](out)
    return out.clamp(0.0, 1.0)


EFFECT_FUNCTIONS = {"perspective": perspective, "blur": blur, "moire": moire, "glare": glare, "color": color}
