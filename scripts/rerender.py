"""Regenerate frames for recorded episodes by replaying their actions (deterministic).

    python scripts/rerender.py data/raw/kenza/MarioCircuit1.TimeTrial/20261122-180000.npz --stride 4
    python scripts/rerender.py data/raw --stride 4          # every episode under a folder

Writes <episode>.frames_s<stride>.npz with `frame_idx` (K,) and `frames` (K, 112, 256, 3) (top half).
"""
import argparse
from pathlib import Path

import numpy as np

from smk.recording import rerender

p = argparse.ArgumentParser()
p.add_argument("path", type=Path)
p.add_argument("--stride", type=int, default=4, help="keep every n-th frame (4 -> 15 Hz)")
p.add_argument("--full", action="store_true", help="keep the full screen instead of the top half")
args = p.parse_args()

files = sorted(args.path.rglob("*.npz")) if args.path.is_dir() else [args.path]
for f in files:
    if ".frames_" in f.name:
        continue
    idx, frames = rerender(f, stride=args.stride, crop_top=not args.full)
    out = f.with_name(f"{f.stem}.frames_s{args.stride}.npz")
    np.savez_compressed(out, frame_idx=idx, frames=frames)
    print(f"{f.name}: {len(frames)} frames, hashes verified -> {out.name}")
