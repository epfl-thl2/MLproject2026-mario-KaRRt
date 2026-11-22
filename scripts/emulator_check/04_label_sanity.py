"""Step 7: label sanity check on the recorded lap.

Plots the RAM trajectory on the track map, and the future heading change along the driven path
at several look-ahead distances (a prototype of the anticipation labels in docs/01_technical_assessment.md §4).
"""
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from smk_env import OUT

d = np.load(OUT / "lap" / "lap_mc1.npz")
log, drivable, frames = d["ram"], d["drivable"], d["frames"]
moving = log[:, 3] > 0
x, y = log[moving, 0] / 32, log[moving, 1] / 32
heading = np.unwrap(log[moving, 2] / 256 * 2 * np.pi)
s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])  # arc length in tiles

horizons = [8, 16, 32]  # tiles ahead (1 tile = 8 px)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(drivable, cmap="gray")
sc = axes[0].scatter(x, y, c=s, s=2, cmap="viridis")
axes[0].set_title("Recorded lap on RAM road map (colour = distance)")
fig.colorbar(sc, ax=axes[0], label="arc length (tiles)")
for h in horizons:
    future = np.interp(s + h, s, heading)
    axes[1].plot(s, np.rad2deg(future - heading), label=f"{h} tiles ahead")
axes[1].axhline(0, color="k", lw=0.5)
axes[1].set_xlabel("distance along lap (tiles)")
axes[1].set_ylabel("heading change ahead (deg, + = right)")
axes[1].set_title("Anticipation label prototype")
axes[1].legend()
fig.tight_layout()
fig.savefig(OUT / "lap" / "label_sanity.png", dpi=100)

idx = np.linspace(0, len(frames) - 1, 6).astype(int)
Image.fromarray(np.concatenate([frames[i] for i in idx], axis=1)).save(OUT / "lap" / "frames_strip.png")
print("saved label_sanity.png and frames_strip.png; lap length", round(s[-1], 1), "tiles")
