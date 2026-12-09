"""Run an exported model on live emulator frames (the hand-over to the live loop).

    from smk.inference import Predictor
    predictor = Predictor("checkpoints/<run>/model.pt")          # see scripts/export_model.py
    every 4th emulator frame (15 Hz, the training rate):
        perception = predictor.perception(obs, t)                 # obs: (224, 256, 3) uint8 screen
        message = policy.step(perception)                         # smk.guidance.GuidancePolicy

The predictor keeps the last ``n_stack`` frames itself and applies exactly the training
preprocessing: top half of the screen (as rerender.py), HUD rows blacked out, average pooling by
the factor stored in the file (2x by default, as smk.dataset.load_run). Call ``reset()`` when a
new race starts.

``moving`` (no turn instructions while the kart stands, e.g. the countdown) is not a model output:
by default it comes from the frames themselves, the mean absolute change between two consecutive
model inputs (HUD masked), as the live loop does without RAM.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch

from smk.dataset import DEFAULT_FACTOR, black_out_hud, downsample
from smk.guidance import Perception
from smk.models import build_model, head_layout, heads_from_layout
from smk.training import TrainConfig, checkpoint_heads, pick_device

SCREEN_TOP = 112             # rows kept from the 224-row screen (rerender.py crop_top)
FORMAT = "smk-model-v1"      # bump if the export file layout changes
MOVING_DIFF = 2.0            # mean |change| (0-255) between consecutive model inputs (every 4th frame):
                             # the kart moves. 2.0 agrees best with RAM speed > 2 tiles/s on 7 tracks


def preprocess(obs: np.ndarray, factor: int = DEFAULT_FACTOR) -> np.ndarray:
    """(224, 256, 3) screen or (112, 256, 3) top half -> (56, 128, 3) uint8 model input."""
    if obs.ndim != 3 or obs.shape[-1] != 3 or obs.shape[0] not in (2 * SCREEN_TOP, SCREEN_TOP):
        raise ValueError(f"expected a (224 or 112, W, 3) frame, got {obs.shape}")
    top = np.array(obs[:SCREEN_TOP], dtype=np.uint8)          # copy: the HUD is blacked out in place
    return downsample(black_out_hud(top[None]), factor)[0]


def export(checkpoint: Path, out: Path, metrics: dict | None = None, factor: int = DEFAULT_FACTOR) -> Path:
    """Write a self-contained model file: weights + training config + head layout + metrics.

    The heads come from the checkpoint and ``factor`` must be the pooling the model was trained
    with: the Predictor rebuilds the model and its preprocessing from the file, not from the
    current code."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = TrainConfig(**ckpt["config"])
    if cfg.model == "constant":
        raise ValueError("the constant baseline (M0) is a reference, not a model to deploy")
    torch.save({"format": FORMAT, "config": ckpt["config"], "model": ckpt["model"], "epoch": ckpt["epoch"],
                "heads": head_layout(checkpoint_heads(ckpt)),
                "preprocess": {"screen_top": SCREEN_TOP, "factor": factor, "hud_masked": True,
                               "rate_hz": 15},
                "val_metrics": metrics or {}}, out)
    return out


class Predictor:
    """Stateful wrapper around an exported model: frames in, head outputs / Perception out."""

    def __init__(self, path: str | Path, device: str = "cpu"):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data.get("format") != FORMAT:
            raise ValueError(f"{path}: not an exported model (run scripts/export_model.py)")
        self.config = TrainConfig(**data["config"])
        self.device = pick_device(device)
        # heads and preprocessing as stored in the file: files exported before a head is added
        # to HEADS still load, and a model trained at another pooling factor gets its own input
        heads = heads_from_layout(data["heads"])
        self.factor = data["preprocess"]["factor"]
        self.model = build_model(self.config, pretrained=False, heads=heads)    # weights from the file
        self.model.load_state_dict(data["model"])
        self.model.to(self.device).eval()
        self.heads = {h.name: h for h in heads}
        self.frames: deque[np.ndarray] = deque(maxlen=self.config.n_stack)
        self.motion: float | None = None          # mean |change| vs the previous input, None at the start

    def reset(self) -> None:
        """Forget the frame history (new race)."""
        self.frames.clear()
        self.motion = None

    @torch.no_grad()
    def predict(self, obs: np.ndarray) -> dict:
        """Add one screen frame and return every head: probabilities for class heads (array),
        a probability for binary heads, a value for regression heads."""
        frame = preprocess(obs, self.factor)
        self.motion = (float(np.abs(frame.astype(np.int16) - self.frames[-1]).mean())
                       if self.frames else None)
        if not self.frames:                       # start of a race: repeat the first frame, as in training
            self.frames.extend([frame] * (self.config.n_stack - 1))
        self.frames.append(frame)
        x = torch.from_numpy(np.stack(self.frames)).permute(0, 3, 1, 2).float().div_(255.0)
        x = x.reshape(1, -1, *x.shape[2:]).to(self.device)
        out = {}
        for name, y in self.model(x).items():
            kind = self.heads[name].kind
            if kind == "class":
                out[name] = torch.softmax(y[0], dim=-1).cpu().numpy()
            elif kind == "binary":
                out[name] = float(torch.sigmoid(y[0]))
            else:
                out[name] = float(y[0])
        return out

    def perception(self, obs: np.ndarray, t: float, moving: bool | None = None) -> Perception:
        """Model outputs in the form the guidance policy expects. ``moving``: given by the caller,
        or (None) from the frame change since the previous call (> MOVING_DIFF; False on the first
        frame). MOVING_DIFF assumes a call every 4th emulator frame (15 Hz, the training rate);
        at another rate pass ``moving`` or retune it. Heads the model does not have keep their
        defaults; with a ``steer_to_line_8`` head, ``steer_angle`` and ``steer_side`` are filled
        from it."""
        p = self.predict(obs)
        if moving is None:
            moving = self.motion is not None and self.motion > MOVING_DIFF
        steer = p.get("steer_to_line_8")            # bearing to the line 8 tiles ahead, radians
        return Perception(t=t, turn_class_8=int(np.argmax(p["turn_class_8"])),
                          turn_class_16=int(np.argmax(p["turn_class_16"])),
                          turn_class_32=int(np.argmax(p["turn_class_32"])),
                          warning_p=p["turn_warning"], wrong_way_p=p["wrong_way"],
                          road_margin=p["road_margin"], moving=moving, steer_angle=steer,
                          steer_side=0 if steer is None else int(np.sign(steer)))
