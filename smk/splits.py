"""The team's frozen train / validation / test split (configs/splits.json).

Use ``split_of(track)`` or ``tracks(part)`` in every script instead of hard-coding track names,
so nobody trains or tunes on a test track by accident.
"""
import json
from functools import lru_cache
from pathlib import Path

SPLITS_FILE = Path(__file__).resolve().parents[1] / "configs" / "splits.json"
PARTS = ("train", "val", "test")


@lru_cache
def load():
    cfg = json.loads(SPLITS_FILE.read_text())
    seen = {}
    for part in PARTS:
        for track in cfg[f"{part}_tracks"]:
            if track in seen:
                raise ValueError(f"{track} is in both {seen[track]} and {part}")
            seen[track] = part
    return cfg


def tracks(part):
    """Track names of 'train', 'val' or 'test'."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}")
    return list(load()[f"{part}_tracks"])


def split_of(track):
    """'train', 'val', 'test', or None for a track outside the split."""
    track = track.split(".")[0]  # accept state names like 'MarioCircuit1.TimeTrial'
    for part in PARTS:
        if track in load()[f"{part}_tracks"]:
            return part
    return None
