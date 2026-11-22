"""Step 5: verify RAM variables with scripted inputs, and render the track tilemap from RAM."""
import csv

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from smk_env import OUT, action, make_env

TILEMAP_OFFSET = 0x12800

out = OUT / "ram"
out.mkdir(parents=True, exist_ok=True)

env = make_env(state="MarioCircuit1.TimeTrial")
env.reset()

# phases: (label, buttons, frames)
phases = [
    ("countdown", (), 240),
    ("accelerate", ("B",), 180),
    ("left", ("B", "LEFT"), 60),
    ("straight", ("B",), 60),
    ("right", ("B", "RIGHT"), 60),
    ("coast", (), 180),
]
rows = []
t = 0
for label, btns, n in phases:
    a = action(env, *btns)
    for _ in range(n):
        obs, _, _, _, info = env.step(a)
        rows.append({"t": t, "phase": label, **info})
        t += 1
    Image.fromarray(obs).save(out / f"after_{label}.png")

keys = list(rows[0].keys())
with open(out / "ram_log.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

for label, *_ in phases:
    sel = [r for r in rows if r["phase"] == label]
    first, last = sel[0], sel[-1]
    print(f"{label:10s} x {first['kart_x']:5d}->{last['kart_x']:5d}  y {first['kart_y']:5d}->{last['kart_y']:5d}  "
          f"dir {first['direction']:3d}->{last['direction']:3d}  speed {first['speed']:4d}->{last['speed']:4d}  "
          f"surface {sorted({r['surface'] for r in sel})}  lap {sorted({r['lap_raw'] for r in sel})}")

# Track tilemap: 128x128 tile ids. MariFlow reads WRAM 0x10000; in stable-retro's get_ram() buffer
# it sits at 0x12800 (found empirically: 100% agreement with the surface variable). Physics table at 0xB00.
ram = env.unwrapped.get_ram()
tiles = ram[TILEMAP_OFFSET:TILEMAP_OFFSET + 128 * 128].reshape(128, 128)
physics = ram[0xB00 + tiles.astype(int)]
print("distinct physics codes:", sorted(set(np.unique(physics).tolist())))

fig, ax = plt.subplots(figsize=(6, 6))
ax.imshow(physics, cmap="gray", origin="upper")
xs = np.array([r["kart_x"] for r in rows]) / 32
ys = np.array([r["kart_y"] for r in rows]) / 32
ax.plot(xs, ys, color="red", lw=1.5)
ax.set_title("Mario Circuit 1: RAM physics map + scripted trajectory (tiles)")
fig.savefig(out / "tilemap_trajectory.png", dpi=110, bbox_inches="tight")
env.close()
