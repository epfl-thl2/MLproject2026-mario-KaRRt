"""Regenerate frames for recorded episodes by replaying their actions (deterministic).

    python scripts/rerender.py data/raw/kenza/MarioCircuit1.TimeTrial/20261122-180000.npz --stride 4
    python scripts/rerender.py data/raw --stride 4          # every episode under a folder

Writes <episode>.frames_s<stride>.npz with `frame_idx` (K,) and `frames` (K, 112, 256, 3) (top half,
what training reads), or <episode>.frames_s<stride>_full.npz with the full 224 x 256 screen (--full),
so the two never overwrite or stand in for each other. Episodes that already have the requested
frames are skipped (--force to redo them). An episode whose replay
diverges (e.g. recorded from an older start state) is reported and the others still run; the
script then exits with an error.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from smk.recording import rerender

p = argparse.ArgumentParser()
p.add_argument("path", type=Path)
p.add_argument("--stride", type=int, default=4, help="keep every n-th frame (4 -> 15 Hz)")
p.add_argument("--full", action="store_true", help="keep the full screen instead of the top half")
p.add_argument("--force", action="store_true", help="also redo episodes that already have frames")
args = p.parse_args()

files = sorted(args.path.rglob("*.npz")) if args.path.is_dir() else [args.path]
diverged = []
for f in files:
    if ".frames_" in f.name:
        continue
    out = f.with_name(f"{f.stem}.frames_s{args.stride}{'_full' if args.full else ''}.npz")
    if out.exists() and not args.force:
        continue
    try:
        idx, frames = rerender(f, stride=args.stride, crop_top=not args.full)
    except RuntimeError as err:                       # replay diverged: checksum mismatch
        print(f"{f.name}: {err}")
        diverged.append(f)
        continue
    np.savez_compressed(out, frame_idx=idx, frames=frames)
    print(f"{f.name}: {len(frames)} frames, hashes verified -> {out.name}")
if diverged:
    sys.exit(f"{len(diverged)} episodes did not replay: " + ", ".join(str(f) for f in diverged))
